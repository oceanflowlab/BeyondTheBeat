"""Train either stage with train-only normalization, EMA and resumable checkpoints."""
import argparse
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset,Subset
from .config import Config
from .data import DanceDataset,Normalizer,fit_semantic_whitening
from .diffusion import StageDiffusion


def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def move(batch,device):
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}


class RamCachedDataset(Dataset):
    """Preload dataset windows in RAM (fp16 music) to eliminate repeated disk I/O."""

    def __init__(self, base_ds, label='split'):
        start_time = time.perf_counter()
        self.items = []
        for idx in range(len(base_ds)):
            item = base_ds[idx]
            cached = {}
            for key, value in item.items():
                if key == 'music' and torch.is_tensor(value):
                    cached[key] = value.to(torch.float16)
                else:
                    cached[key] = value
            self.items.append(cached)
        print(f'[RAMCache] Preloaded {len(self.items)} {label} windows in {time.perf_counter()-start_time:.1f}s', flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        out = dict(self.items[idx])
        if 'music' in out and torch.is_tensor(out['music']):
            out['music'] = out['music'].float()
        return out


def emotion_sampling_weights(dataset):
    """Mild inverse-frequency weights over each train window's majority emotion."""
    labels=[]
    for entry,start,end in dataset.entries:
        with np.load(dataset.root/entry['path'],allow_pickle=False) as sample:
            valid=sample['valid_mask'][start:end]
            emotion=sample['emotion'][start:end][valid]
        if not len(emotion):raise ValueError('Balanced sampling requires valid emotion frames')
        labels.append(int(np.bincount(emotion,minlength=5).argmax()))
    labels=torch.tensor(labels,dtype=torch.long)
    counts=torch.bincount(labels,minlength=5).clamp_min(1).double()
    return counts[labels].pow(-.35)


def epoch_order(dataset,seed,epoch,weights=None,generator=None):
    if generator is None:generator=torch.Generator().manual_seed(seed+epoch)
    if weights is None:return torch.randperm(len(dataset),generator=generator).tolist()
    return torch.multinomial(weights,len(dataset),replacement=True,generator=generator).tolist()


class WarmupCosineScheduler:
    """Epoch-based warmup/cosine LR with an explicit, resumable next-epoch state.

    Epoch zero starts at ``warmup_start_lr`` when warmup is enabled. The LR
    reaches the configured peak at the warmup boundary and, when there are at
    least two post-warmup epochs, the floor at the final training epoch. A
    single post-warmup epoch runs at the peak and reaches the floor at the next
    boundary; this also applies to a one-epoch run without warmup. Mid-epoch
    checkpoints retain the current epoch LR.
    """
    def __init__(self,optimizer,total_epochs,warmup_epochs=0,base_lr=None,
                 min_lr=1e-5,warmup_start_lr=1e-6):
        if total_epochs<1 or warmup_epochs<0 or warmup_epochs>=total_epochs:
            raise ValueError('Cosine schedule requires 0 <= warmup_epochs < epochs')
        self.optimizer=optimizer
        self.total_epochs=int(total_epochs);self.warmup_epochs=int(warmup_epochs)
        self.base_lrs=[float(group['lr'] if base_lr is None else base_lr)
                       for group in optimizer.param_groups]
        self.min_lr=float(min_lr);self.warmup_start_lr=float(warmup_start_lr)
        self.last_epoch=0
        self._set_lr()

    def _set_lr(self):
        for group,base_lr in zip(self.optimizer.param_groups,self.base_lrs):
            if self.warmup_epochs and self.last_epoch<self.warmup_epochs:
                fraction=self.last_epoch/self.warmup_epochs
                lr=self.warmup_start_lr+(base_lr-self.warmup_start_lr)*fraction
            else:
                duration=max(1,self.total_epochs-self.warmup_epochs-1)
                fraction=min(1.,max(0.,(self.last_epoch-self.warmup_epochs)/duration))
                lr=self.min_lr+.5*(base_lr-self.min_lr)*(1+math.cos(math.pi*fraction))
            group['lr']=lr

    def step(self,epoch=None):
        self.last_epoch=self.last_epoch+1 if epoch is None else int(epoch)
        self._set_lr()

    def state_dict(self):
        return dict(total_epochs=self.total_epochs,warmup_epochs=self.warmup_epochs,
                    base_lrs=list(self.base_lrs),min_lr=self.min_lr,
                    warmup_start_lr=self.warmup_start_lr,last_epoch=self.last_epoch)

    def load_state_dict(self,state):
        expected=self.state_dict()
        for key in expected:
            if key!='last_epoch' and state.get(key)!=expected[key]:
                raise ValueError('Resume cosine schedule differs: '+key)
        self.last_epoch=int(state['last_epoch']);self._set_lr()


def ema_effective_decay(decay,step,warmup=False):
    return min(decay,(1+step)/(10+step)) if warmup else decay


def save_checkpoint(path,model,ema,optimizer,epoch,next_batch,step,root,
                    best_val_loss=float('inf'),scheduler=None,training_options=None,scaler=None):
    payload=dict(stage=model.stage,config=asdict(model.config),model=model.state_dict(),ema=ema.state_dict(),
                 normalizer=model.normalizer.state_dict(),optimizer=optimizer.state_dict(),
                 epoch=epoch,next_batch=next_batch,global_step=step,data_root=str(Path(root).resolve()),
                 best_val_loss=float(best_val_loss),scheduler=scheduler.state_dict() if scheduler else None,
                 training_options=training_options or dict(lr_schedule='constant',warmup_epochs=0,ema_warmup=False),
                 scaler=scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
                 rng=dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate(),
                          cuda=torch.cuda.get_rng_state(next(model.parameters()).device)
                          if next(model.parameters()).device.type=='cuda' else None))
    path=Path(path);temporary=path.with_suffix('.pt.tmp');torch.save(payload,temporary);temporary.replace(path)


def train(args):
    torch.set_num_threads(args.cpu_threads)
    config=Config.load(args.config);seed_everything(config.seed)
    min_lr=float(getattr(args,'min_lr',2e-5))
    if not math.isfinite(min_lr) or min_lr<0:
        raise ValueError('--min-lr must be finite and nonnegative')
    training_options=dict(lr_schedule=getattr(args,'lr_schedule','constant'),
                          warmup_epochs=getattr(args,'warmup_epochs',0),
                          min_lr=min_lr,
                          ema_warmup=getattr(args,'ema_warmup',False),
                          amp=getattr(args,'amp',False),tf32=getattr(args,'tf32',False),
                          balanced_emotion=config.balanced_emotion or getattr(args,'balanced_emotion',False))
    if training_options['lr_schedule'] not in {'constant','cosine'}:
        raise ValueError('Unknown LR schedule')
    if training_options['warmup_epochs']<0:
        raise ValueError('--warmup-epochs must be nonnegative')
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA requested but unavailable')
    amp_enabled=training_options['amp'] and device.type=='cuda'
    amp_dtype=(torch.bfloat16 if amp_enabled and torch.cuda.is_bf16_supported() else torch.float16)
    scaler=torch.cuda.amp.GradScaler(enabled=amp_enabled and amp_dtype==torch.float16)
    if device.type=='cuda' and training_options['tf32']:
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        torch.set_float32_matmul_precision('high')
    resume=torch.load(args.resume,map_location='cpu',weights_only=False) if args.resume else None
    if resume and (asdict(Config(**resume['config']))!=asdict(config) or resume['stage']!=args.stage):
        raise ValueError('Checkpoint configuration/stage differs')
    if resume:
        previous_options=resume.get('training_options',dict(lr_schedule='constant',warmup_epochs=0,ema_warmup=False))
        previous_options={**dict(amp=False,tf32=False,balanced_emotion=False,min_lr=1e-5),**previous_options}
        compare_prev=dict(previous_options)
        compare_curr=dict(training_options)
        if compare_prev.get('lr_schedule')=='constant' and compare_curr.get('lr_schedule')=='constant':
            compare_prev.pop('min_lr',None);compare_curr.pop('min_lr',None)
        if compare_prev!=compare_curr:
            raise ValueError('Resume LR schedule/EMA warmup options differ')
    if resume and resume['data_root']!=str(Path(args.data).resolve()):
        raise ValueError('Resume must use the same prepared data root')
    normalizer=Normalizer()
    if resume:normalizer.load_state_dict(resume['normalizer'])
    else:normalizer=Normalizer.fit(args.data,mode=config.norm_mode,root_scale=config.root_scale)
    dataset=DanceDataset(args.data,'train',config,normalizer,args.stage,args.allow_unreviewed)
    model=StageDiffusion(config,args.stage,copy.deepcopy(normalizer)).to(device)
    if config.whiten_semantic and not resume:
        sem_mean,sem_whiten=fit_semantic_whitening(args.data)
        model.model.condition.sem_mean.copy_(sem_mean.to(device))
        model.model.condition.sem_whiten.copy_(sem_whiten.to(device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    scheduler=(WarmupCosineScheduler(optimizer,args.epochs,training_options['warmup_epochs'],
                                     config.learning_rate,min_lr=training_options['min_lr'])
               if training_options['lr_schedule']=='cosine' else None)
    best_val_loss=float('inf')
    epoch=step=batch_offset=0
    if resume:
        model.load_state_dict(resume['model']);ema.load_state_dict(resume['ema']);optimizer.load_state_dict(resume['optimizer'])
        if scaler.is_enabled() and resume.get('scaler') is not None:scaler.load_state_dict(resume['scaler'])
        epoch=resume['epoch'];step=resume['global_step'];batch_offset=resume['next_batch']
        best_val_loss=float(resume.get('best_val_loss',float('inf')))
        if scheduler is not None:
            if resume.get('scheduler') is None:raise ValueError('Cosine checkpoint has no scheduler state')
            scheduler.load_state_dict(resume['scheduler'])
            if scheduler.last_epoch!=epoch:raise ValueError('Checkpoint scheduler epoch differs')
        torch.set_rng_state(resume['rng']['torch']);np.random.set_state(resume['rng']['numpy']);random.setstate(resume['rng']['python'])
        if device.type=='cuda' and resume['rng']['cuda'] is not None:torch.cuda.set_rng_state(resume['rng']['cuda'],device)
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True);config.save(output/'config.json')
    (output/'run.json').write_text(json.dumps(dict(stage=args.stage,data_root=str(Path(args.data).resolve()),
                                                  allow_unreviewed=args.allow_unreviewed,training_windows=len(dataset),
                                                  device=str(device),training_options=training_options,
                                                  amp_enabled=amp_enabled,amp_dtype=str(amp_dtype) if amp_enabled else None,
                                                  tf32_enabled=device.type=='cuda' and training_options['tf32'],
                                                  physical_cuda_visible_devices=__import__('os').environ.get('CUDA_VISIBLE_DEVICES'),
                                                  optimizer='AdamW; implementation choice, not a paper-specified optimizer'),indent=2)+'\n')
    if args.max_steps is not None and args.max_steps<=step:
        raise ValueError('--max-steps is a total optimizer-step limit and must exceed resumed global_step')
    try:
        validation=DanceDataset(args.data,'val',config,normalizer,args.stage,args.allow_unreviewed)
    except ValueError as error:
        if 'No val windows' not in str(error):raise
        validation=None
    val_every=int(getattr(args,'val_every',1))
    save_every=int(getattr(args,'save_every',1))
    if val_every<1 or save_every<1:
        raise ValueError('--val-every and --save-every must be >= 1')
    sampling_weights=emotion_sampling_weights(dataset) if training_options['balanced_emotion'] else None
    cache_ram=bool(getattr(args,'cache_ram',False))
    train_data=RamCachedDataset(dataset,'train') if cache_ram else dataset
    val_data=RamCachedDataset(validation,'val') if (validation is not None and cache_ram) else validation
    pin_memory=(device.type=='cuda')
    epoch_durations=[]
    while epoch<args.epochs:
        epoch_start=time.perf_counter()
        generator=torch.Generator().manual_seed(config.seed+epoch)
        order=epoch_order(train_data,config.seed,epoch,sampling_weights,generator)
        loader=DataLoader(Subset(train_data,order),batch_size=args.batch_size,num_workers=args.workers,
                          shuffle=False,generator=generator,pin_memory=pin_memory)
        model.train();averages={};seen=0
        for batch_index,batch in enumerate(loader):
            if batch_index<batch_offset:continue
            batch=move(batch,device);optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled,dtype=amp_dtype):
                losses=model.training_loss(batch)
            if not torch.isfinite(losses['total']):raise FloatingPointError('Non-finite training loss')
            scaler.scale(losses['total']).backward()
            scaler.unscale_(optimizer)
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            step+=1;seen+=1
            with torch.no_grad():
                decay=ema_effective_decay(config.ema_decay,step,training_options['ema_warmup'])
                for target,source in zip(ema.parameters(),model.parameters()):target.lerp_(source,1-decay)
                for target,source in zip(ema.buffers(),model.buffers()):target.copy_(source)
            for key,value in losses.items():averages[key]=averages.get(key,0.)+float(value.detach())
            if step%args.log_every==0 or seen==1:
                print(json.dumps(dict(stage=args.stage,epoch=epoch,step=step,gradient_norm=float(grad),
                                      **{k:float(v.detach()) for k,v in losses.items()})),flush=True)
            if args.max_steps is not None and step>=args.max_steps:
                save_checkpoint(output/'last.pt',model,ema,optimizer,epoch,batch_index+1,step,args.data,
                                best_val_loss,scheduler,training_options,scaler)
                return
        train_seconds=time.perf_counter()-epoch_start
        validation_start=time.perf_counter()
        summary=dict(epoch=epoch,step=step,learning_rate=optimizer.param_groups[0]['lr'],
                     train_seconds=train_seconds,steps_in_epoch=seen,
                     **{k:v/max(1,seen) for k,v in averages.items()})
        next_epoch=epoch+1
        is_last=(next_epoch==args.epochs)
        if val_data is not None and (next_epoch%val_every==0 or is_last):
            ema.eval()
            devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
            with torch.no_grad(),torch.random.fork_rng(devices=devices),torch.cuda.amp.autocast(enabled=amp_enabled,dtype=amp_dtype):
                torch.manual_seed(config.seed)
                validation_total=validation_count=0
                for batch in DataLoader(val_data,batch_size=args.batch_size):
                    batch=move(batch,device);count=len(batch['motion'])
                    validation_total+=float(ema.training_loss(batch)['total'])*count
                    validation_count+=count
                summary['val_loss']=validation_total/validation_count
        summary['validation_seconds']=time.perf_counter()-validation_start
        checkpoint_start=time.perf_counter()
        improved=val_data is not None and 'val_loss' in summary and summary['val_loss']<best_val_loss
        if improved:best_val_loss=summary['val_loss']
        epoch=next_epoch;batch_offset=0
        if scheduler is not None:scheduler.step(epoch)
        if improved:
            save_checkpoint(output/'best.pt',model,ema,optimizer,epoch,0,step,args.data,
                            best_val_loss,scheduler,training_options,scaler)
        if epoch%save_every==0 or is_last:
            save_checkpoint(output/'last.pt',model,ema,optimizer,epoch,0,step,args.data,
                            best_val_loss,scheduler,training_options,scaler)
        if is_last:
            save_checkpoint(output/f'{args.stage}_ep{epoch}.pt',model,ema,optimizer,epoch,0,step,args.data,
                            best_val_loss,scheduler,training_options,scaler)
        summary['checkpoint_seconds']=time.perf_counter()-checkpoint_start
        summary['epoch_seconds']=time.perf_counter()-epoch_start
        epoch_durations.append(summary['epoch_seconds'])
        summary['eta_seconds']=(args.epochs-epoch)*sum(epoch_durations)/len(epoch_durations)
        with (output/'history.jsonl').open('a') as file:file.write(json.dumps(summary)+'\n')
        print(json.dumps(summary),flush=True)


def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['motif','completion'],required=True)
    parser.add_argument('--config',default=str(Path(__file__).resolve().parents[1]/'configs/default.json'))
    parser.add_argument('--data',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--device',default='cpu');parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--epochs',type=int,default=200);parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--cpu-threads',type=int,default=4);parser.add_argument('--log-every',type=int,default=20)
    parser.add_argument('--max-steps',type=int);parser.add_argument('--resume')
    parser.add_argument('--allow-unreviewed',action='store_true')
    parser.add_argument('--lr-schedule',choices=['constant','cosine'],default='constant')
    parser.add_argument('--warmup-epochs',type=int,default=0)
    parser.add_argument('--min-lr',type=float,default=2e-5,help='Minimum learning rate for cosine schedule')
    parser.add_argument('--ema-warmup',action='store_true')
    parser.add_argument('--cache-ram',action='store_true',help='Preload train/val windows in RAM (fp16 music) for faster training')
    parser.add_argument('--val-every',type=int,default=1,help='Run validation every N epochs (and on final epoch)')
    parser.add_argument('--save-every',type=int,default=1,help='Save last.pt every N epochs (and on final epoch)')
    parser.add_argument('--amp',action='store_true',help='Use CUDA bf16 autocast or fp16 with GradScaler')
    parser.add_argument('--tf32',action='store_true',help='Allow CUDA TF32 matrix multiplication')
    parser.add_argument('--balanced-emotion',action='store_true',help='Mild deterministic inverse-frequency epoch sampling')
    return parser


def main(argv=None):
    train(build_parser().parse_args(argv))


if __name__=='__main__':
    main()
