import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from .geometry import t_pose

ARRAY_FIELDS = ('motion','semantic','music','emotion','motif_mask','valid_mask')


def validate_splits(manifest):
    groups = {}
    names = set()
    for entry in manifest['samples']:
        if entry['name'] in names:
            raise ValueError('Duplicate sample name: '+entry['name'])
        names.add(entry['name'])
        group = entry.get('group_id', entry.get('clip_id'))
        if not group:
            raise ValueError('Every sample needs a source group_id')
        split = entry['split']
        if split not in {'train','val','test'}:
            raise ValueError('Unknown split: '+split)
        if group in groups and groups[group] != split:
            raise ValueError('Source group appears in multiple splits: '+group)
        groups[group] = split


class Normalizer(nn.Module):
    def __init__(self, minimum=None, maximum=None):
        super().__init__()
        self.register_buffer('minimum',torch.zeros(151) if minimum is None else torch.as_tensor(minimum,dtype=torch.float32))
        self.register_buffer('maximum',torch.ones(151) if maximum is None else torch.as_tensor(maximum,dtype=torch.float32))

    def normalize(self, motion):
        return 2*(motion-self.minimum)/(self.maximum-self.minimum).clamp_min(1e-5)-1

    def denormalize(self, motion):
        return (motion+1)*.5*(self.maximum-self.minimum).clamp_min(1e-5)+self.minimum

    def placeholder(self):
        return self.normalize(t_pose(self.minimum.device))

    @classmethod
    def fit(cls, root, mode='minmax', root_scale=2.0):
        if mode not in {'minmax', 'edge_scale'}:
            raise ValueError('Unknown normalization mode')
        if not np.isfinite(root_scale) or root_scale <= 0:
            raise ValueError('root_scale must be finite and positive')
        root = Path(root)
        manifest = json.loads((root/'manifest.json').read_text())
        validate_splits(manifest)
        pose = t_pose()
        lo, hi, count = pose.clone(),pose.clone(),0
        root_sum = torch.zeros(3, dtype=torch.float64)
        for entry in manifest['samples']:
            if entry['split'] != 'train':
                continue
            with np.load(root/entry['path'],allow_pickle=False) as sample:
                motion = torch.from_numpy(sample['motion'][sample['valid_mask']])
            if len(motion):
                if mode == 'minmax':
                    lo=torch.minimum(lo,motion.amin(0)); hi=torch.maximum(hi,motion.amax(0))
                else:
                    root_sum += motion[:, 4:7].double().sum(0)
                count += len(motion)
        if count == 0:
            raise ValueError('No valid training frames; never fit a normalizer on val/test')
        if mode == 'edge_scale':
            root_mean = (root_sum / count).float()
            lo[4:7], hi[4:7] = root_mean-root_scale, root_mean+root_scale
            lo[7:], hi[7:] = -1., 1.
        hi[:4]=1;lo[:4]=0
        return cls(lo,hi)


def compute_beat_features(beats):
    """Six finite, time-aligned beat channels; unbounded phase is zero.

    Previous/next distances include the current frame at a beat. Phase is
    defined between beats only; empty and singleton sequences have zero phase.
    """
    beats = np.asarray(beats, dtype=bool)
    if beats.ndim != 1:
        raise ValueError('beats must be a one-dimensional sequence')
    result = np.zeros((len(beats), 6), dtype=np.float32)
    indices = np.flatnonzero(beats)
    if not len(indices):
        return result
    result[:, 0] = beats
    frames = np.arange(len(beats))
    previous = np.searchsorted(indices, frames, side='right') - 1
    following = np.searchsorted(indices, frames, side='left')
    has_previous, has_next = previous >= 0, following < len(indices)
    d_previous = np.full(len(beats), np.inf)
    d_next = np.full(len(beats), np.inf)
    d_previous[has_previous] = frames[has_previous] - indices[previous[has_previous]]
    d_next[has_next] = indices[following[has_next]] - frames[has_next]
    result[:, 1] = np.exp(-np.minimum(d_previous, d_next) / 3.)
    result[:, 2] = np.exp(-d_previous / 6.)
    result[:, 3] = np.exp(-d_next / 6.)
    if len(indices) >= 2:
        bounded = has_previous & has_next
        distance = d_previous + d_next
        phase = np.zeros(len(beats))
        between = bounded & (distance > 0)
        phase[between] = d_previous[between] / distance[between]
        result[bounded, 4] = np.sin(2*np.pi*phase[bounded])
        result[bounded, 5] = np.cos(2*np.pi*phase[bounded])
    return result


def fit_semantic_whitening(root, eps=1e-2):
    """Fit frame-weighted ZCA on valid train semantics without opening val/test.

    Exactly repeated semantic rows are counted before the covariance product.
    This retains every frame's weight while avoiding repeated lyric vectors.
    The matrix is scaled so training output has unit root mean square.
    """
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    validate_splits(manifest)
    total = np.zeros(512, dtype=np.float64)
    second = np.zeros((512, 512), dtype=np.float64)
    count = 0
    for entry in manifest['samples']:
        if entry['split'] != 'train':
            continue
        with np.load(root/entry['path'], allow_pickle=False) as sample:
            semantic = sample['semantic'][sample['valid_mask']]
        if semantic.ndim != 2 or semantic.shape[1] != 512 or not np.isfinite(semantic).all():
            raise ValueError('Expected finite 512-dimensional training semantics')
        if not len(semantic):
            continue
        rows, counts = np.unique(semantic, axis=0, return_counts=True)
        rows = rows.astype(np.float64)
        total += (rows * counts[:, None]).sum(0)
        weighted = rows * np.sqrt(counts[:, None])
        second += weighted.T @ weighted
        count += len(semantic)
    if count == 0:
        raise ValueError('No valid training frames; never fit whitening on val/test')
    mean = total / count
    covariance = second/count - np.outer(mean, mean)
    eigenvalues, vectors = np.linalg.eigh((covariance + covariance.T) * .5)
    eigenvalues = np.maximum(eigenvalues, 0.)
    matrix = (vectors * (1./np.sqrt(eigenvalues + eps))) @ vectors.T
    rms = np.sqrt(np.mean(eigenvalues / (eigenvalues + eps)))
    if rms > 1e-12:
        matrix /= rms
    return torch.from_numpy(mean.astype(np.float32)), torch.from_numpy(matrix.astype(np.float32))


def _load_music(sample, music_source_dir=None, entry=None, frame_slice=None):
    """Read inline music first, or the manifest's shared source without copying it."""
    if 'music' in sample:
        music = sample['music']
    else:
        if music_source_dir is None or entry is None or not entry.get('music_path'):
            raise ValueError('Sample has no music; provide music_source_dir and entry music_path')
        music_path = Path(music_source_dir) / entry['music_path']
        with np.load(music_path, allow_pickle=False) as source:
            if 'music' not in source:
                raise ValueError(f'Music source has no music array: {music_path}')
            music = source['music']
    return music if frame_slice is None else music[frame_slice]


def validate_sample(sample, config, music_source_dir=None, entry=None):
    """Validate inline samples or samples referencing manifest-level shared music.

    ``music_source_dir`` is the resolved source directory and ``entry`` is the
    manifest sample entry. The original two-argument API remains supported.
    """
    n=len(sample['motion'])
    music = _load_music(sample, music_source_dir, entry)
    for name,dim in [('motion',151),('semantic',config.semantic_dim),('music',config.music_dim)]:
        value = music if name == 'music' else sample[name]
        if value.shape!=(n,dim) or not np.isfinite(value).all():
            raise ValueError(f'Invalid {name}: {value.shape}')
    for name in ['emotion','motif_mask','valid_mask']:
        if sample[name].shape!=(n,):raise ValueError(name)
    if sample['emotion'].dtype.kind not in 'iu' or not ((sample['emotion']>=0)&(sample['emotion']<5)).all():raise ValueError('Unknown emotion id')
    if sample['motif_mask'].dtype!=np.bool_ or sample['valid_mask'].dtype!=np.bool_:
        raise ValueError('Frame masks must be boolean')
    if np.any(sample['motif_mask'] & ~sample['valid_mask']):raise ValueError('A motif cannot be an invalid frame')


class DanceDataset(Dataset):
    def __init__(self, root, split, config, normalizer, stage='motif', allow_unreviewed=False):
        self.root=Path(root);self.config=config;self.normalizer=normalizer
        manifest=json.loads((self.root/'manifest.json').read_text())
        validate_splits(manifest)
        source = manifest.get('music_source_dir')
        self.music_source_dir = None if source is None else Path(source)
        if self.music_source_dir is not None and not self.music_source_dir.is_absolute():
            self.music_source_dir = self.root / self.music_source_dir
        if manifest['music_dim']!=config.music_dim or manifest['fps']!=config.fps:
            raise ValueError('Dataset music dimension/FPS differs from model config')
        if manifest.get('contains_unreviewed') and not allow_unreviewed:
            raise ValueError('Candidate data requires explicit --allow-unreviewed for a debug run')
        self.entries=[]
        for entry in manifest['samples']:
            if entry['split']!=split:continue
            with np.load(self.root/entry['path'],allow_pickle=False) as sample:
                arrays={k:sample[k] for k in ARRAY_FIELDS if k in sample}
                validate_sample(arrays,config,self.music_source_dir,entry)
                n=len(arrays['motion'])
                for start in range(0,n,config.frames):
                    end=min(n,start+config.frames);valid=arrays['valid_mask'][start:end];motif=arrays['motif_mask'][start:end]
                    selected=valid & (motif if stage=='motif' else ~motif)
                    if selected.any():self.entries.append((entry,start,end))
        if not self.entries:raise ValueError(f'No {split} windows with supervised {stage} frames')

    def __len__(self):return len(self.entries)

    def __getitem__(self,index):
        entry,start,end=self.entries[index];frames=self.config.frames
        with np.load(self.root/entry['path'],allow_pickle=False) as file:
            raw={}
            for key in ARRAY_FIELDS:
                value=(_load_music(file,self.music_source_dir,entry,slice(start,end))
                       if key=='music' else file[key][start:end])
                raw[key]=torch.from_numpy(value.copy())
            beats = (file['beats'] if 'beats' in file else
                     np.zeros(len(file['valid_mask']), dtype=bool))
            if beats.shape != file['valid_mask'].shape:
                raise ValueError('beats must match the sample frame count')
            raw['beat_features'] = torch.from_numpy(compute_beat_features(beats)[start:end])
        raw['motion']=self.normalizer.normalize(raw['motion'].float())
        result={}
        for key,value in raw.items():
            shape=(frames,)+value.shape[1:]
            padded=torch.zeros(shape,dtype=value.dtype)
            if key=='motion':padded[:]=self.normalizer.placeholder()
            padded[:len(value)]=value
            result[key]=padded
        result['beat_features'][~result['valid_mask']] = 0.
        result['name']=entry['name']+f'_{start}:{end}'
        return result
