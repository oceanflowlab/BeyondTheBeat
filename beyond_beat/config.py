from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


@dataclass
class Config:
    fps: int = 30
    frames: int = 150
    motion_dim: int = 151
    semantic_dim: int = 512
    music_dim: int = 4800
    music_type: str = 'jukebox'
    latent_dim: int = 512
    ff_size: int = 1024
    layers: int = 8
    heads: int = 8
    dropout: float = .1
    diffusion_steps: int = 1000
    condition_dropout: float = .25
    guidance: float = 2.
    learning_rate: float = 4e-4
    weight_decay: float = .02
    ema_decay: float = .9999
    position_weight: float = 1.
    velocity_weight: float = 1.
    foot_weight: float = 1.
    completion_noise: str = 'ddpm'
    seed: int = 1234
    norm_mode: str = 'minmax'
    root_scale: float = 2.0
    whiten_semantic: bool = False
    music_layernorm: bool = False
    use_beat_features: bool = False
    recon_weight: float = 1.0
    motion_vel_weight: float = 0.0
    snr_weight_mode: str = 'none'
    snr_gamma: float = 5.0
    snr_min_weight: float = 0.25
    anchor_noise_std: float = 0.0
    balanced_emotion: bool = False

    def __post_init__(self):
        if self.norm_mode not in {'minmax', 'edge_scale'}:
            raise ValueError('Unknown normalization mode')
        if self.snr_weight_mode not in {'none', 'soft_min_snr'}:
            raise ValueError('Unknown SNR weighting mode')
        for name in ('root_scale', 'snr_gamma', 'snr_min_weight'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be finite and positive')
        if self.snr_min_weight > self.snr_gamma:
            raise ValueError('snr_min_weight must not exceed snr_gamma')
        for name in ('recon_weight', 'motion_vel_weight', 'anchor_noise_std'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(name + ' must be finite and nonnegative')
        if self.motion_dim != 151:
            raise ValueError('Expected 4 contacts + 3 root translations + 24 x 6 rotations')
        if self.music_type not in {'jukebox', 'baseline'} or self.music_dim != {'jukebox':4800,'baseline':35}[self.music_type]:
            raise ValueError('Jukebox uses 4800 dimensions; baseline uses 35 and is a debug/ablation setting')
        if self.completion_noise not in {'ddpm', 'paper_gaussian'}:
            raise ValueError('Unknown completion noising rule')
        if self.latent_dim % self.heads or self.latent_dim % 2 or self.frames < 2 or self.diffusion_steps < 2:
            raise ValueError('Invalid attention, sequence or diffusion dimensions')

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding='utf-8')))

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n', encoding='utf-8')
