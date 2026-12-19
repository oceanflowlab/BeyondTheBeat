"""x0 DDPM with disjoint optimization masks and exact motif preservation."""
import torch
from torch import nn
from .model import Denoiser
from .vendor.edge.utils import make_beta_schedule,extract
from .losses import weighted_masked_mean,physical_losses,motion_velocity_loss


class StageDiffusion(nn.Module):
    def __init__(self,config,stage,normalizer):
        super().__init__()
        self.config=config;self.stage=stage;self.normalizer=normalizer
        self.model=Denoiser(config,stage)
        beta=torch.as_tensor(make_beta_schedule('cosine',config.diffusion_steps),dtype=torch.float32)
        alpha=1-beta;bars=alpha.cumprod(0);previous=torch.cat((torch.ones(1),bars[:-1]))
        self.register_buffer('sqrt_alpha_bar',bars.sqrt())
        self.register_buffer('sqrt_one_minus_alpha_bar',(1-bars).sqrt())
        self.register_buffer('posterior_variance',beta*(1-previous)/(1-bars))
        self.register_buffer('posterior_coef1',beta*previous.sqrt()/(1-bars))
        self.register_buffer('posterior_coef2',(1-previous)*alpha.sqrt()/(1-bars))
        # Optional buffers preserve strict loading of all legacy checkpoints.
        if config.snr_weight_mode=='soft_min_snr':
            snr=bars/(1-bars).clamp_min(1e-8)
            weights=snr.clamp(min=config.snr_min_weight,max=config.snr_gamma)
            self.register_buffer('snr_weight',weights/weights.mean())

    def q_sample(self,clean,timesteps,noise=None):
        if noise is None:noise=torch.randn_like(clean)
        return extract(self.sqrt_alpha_bar,timesteps,clean.shape)*clean+extract(self.sqrt_one_minus_alpha_bar,timesteps,clean.shape)*noise

    def optimization_mask(self,batch):
        return batch['valid_mask'] & (batch['motif_mask'] if self.stage=='motif' else ~batch['motif_mask'])

    def training_input(self,batch,timesteps,noise=None):
        selected=self.optimization_mask(batch)
        clean=batch['motion']
        placeholder=self.normalizer.placeholder().expand_as(clean)
        fixed=placeholder if self.stage=='motif' else clean
        if self.stage=='completion' and self.config.completion_noise=='paper_gaussian':
            noisy=torch.randn_like(clean) if noise is None else noise
        else:
            noisy=self.q_sample(clean,timesteps,noise)
        x=torch.where(selected[...,None],noisy,fixed)
        if self.training and self.stage=='completion' and self.config.anchor_noise_std>0:
            # Perturb only input anchors; clean targets and reverse clamps stay exact.
            anchors=clean+torch.randn_like(clean)*self.config.anchor_noise_std
            anchors=torch.cat((anchors[...,:4].clamp(-1,1),anchors[...,4:]),dim=-1)
            known=batch['valid_mask']&batch['motif_mask']
            x=torch.where(known[...,None],anchors,x)
        return x,selected

    def predict(self,x,t,batch,dropout=0.):
        args=(x,t,batch['semantic'],batch['emotion'],batch['music'],
              batch['motif_mask'],batch['valid_mask'],dropout)
        beats=batch.get('beat_features')
        return self.model(*args,beat_features=beats) if beats is not None else self.model(*args)

    def training_loss(self,batch,timesteps=None,noise=None):
        if timesteps is None:timesteps=torch.randint(self.config.diffusion_steps,(len(batch['motion']),),device=batch['motion'].device)
        noisy,selected=self.training_input(batch,timesteps,noise)
        prediction=self.predict(noisy,timesteps,batch,self.config.condition_dropout if self.training else 0.)
        placeholder=self.normalizer.placeholder().expand_as(prediction)
        fixed=placeholder if self.stage=='motif' else batch['motion']
        prediction=torch.where(selected[...,None],prediction,fixed)
        target=torch.where(selected[...,None],batch['motion'],fixed)
        sample_weight=(extract(self.snr_weight,timesteps,(len(prediction),))
                       if self.config.snr_weight_mode=='soft_min_snr' else None)
        reconstruction=weighted_masked_mean((prediction-target).square(),selected,sample_weight)
        # Stage 1 is sparse: never penalize transitions from a motif to a T-pose.
        phys_valid=batch['valid_mask'] if self.stage=='completion' else selected
        physical=physical_losses(prediction,target,selected,phys_valid,self.normalizer,self.config.fps,
                                 weight=sample_weight)
        motion_vel=(motion_velocity_loss(prediction,target,selected,phys_valid,weight=sample_weight)
                    if self.config.motion_vel_weight>0 else reconstruction.new_zeros(()))
        total=(self.config.recon_weight*reconstruction+self.config.motion_vel_weight*motion_vel+
               self.config.position_weight*physical['position']+
               self.config.velocity_weight*physical['velocity']+self.config.foot_weight*physical['foot'])
        return dict(total=total,reconstruction=reconstruction,motion_vel=motion_vel,**physical)

    @torch.no_grad()
    def sample(self,batch,anchors=None,anchor_mask=None,guidance=None):
        shape=(*batch['valid_mask'].shape,self.config.motion_dim)
        placeholder=self.normalizer.placeholder().expand(shape)
        valid=batch['valid_mask'];motif=batch['motif_mask']&valid
        if self.stage=='motif':
            fixed=placeholder;known=~motif
        else:
            if anchors is None:raise ValueError('Completion requires generated motif anchors')
            fixed=anchors;known=motif if anchor_mask is None else anchor_mask&valid
            known=known|~valid
            fixed=torch.where(valid[...,None],fixed,placeholder)
        x=torch.where(known[...,None],fixed,torch.randn_like(fixed))
        weight=self.config.guidance if guidance is None else guidance
        for step in reversed(range(self.config.diffusion_steps)):
            t=torch.full((len(x),),step,device=x.device,dtype=torch.long)
            conditional=self.predict(x,t,batch,0.)
            if weight==1:
                clean=conditional
            else:
                unconditional=self.predict(x,t,batch,1.)
                clean=unconditional+weight*(conditional-unconditional)
            clean=torch.where(known[...,None],fixed,clean)
            mean=extract(self.posterior_coef1,t,x.shape)*clean+extract(self.posterior_coef2,t,x.shape)*x
            if step:mean=mean+extract(self.posterior_variance,t,x.shape).sqrt()*torch.randn_like(x)
            x=torch.where(known[...,None],fixed,mean)
        return x
