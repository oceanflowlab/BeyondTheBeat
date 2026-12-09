"""Frozen lyric-dance alignment and dance emotion evaluators for Table 2 scoring."""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .geometry import forward_kinematics, t_pose

FEATURE_DIM = 295
DEFAULT_EVALUATOR_REL = Path('evaluators') / 'kids_seg_evaluators.pt'
TEXT_FEATURE_CANDIDATES = ('text_features.npz', 'clean_v3_text_features.npz')


def kinematic_features(motion, valid_mask=None, fps=30):
    """Return 72 positions + 72 velocities + 144 rotations + 3 root-v + 4 contacts."""
    motion = torch.as_tensor(motion)
    if not motion.is_floating_point():
        motion = motion.float()
    if motion.ndim < 2 or motion.shape[-1] != 151 or motion.shape[-2] < 1:
        raise ValueError('Expected nonempty motion [...,time,151]')
    valid = (torch.ones(motion.shape[:-1], dtype=torch.bool, device=motion.device)
             if valid_mask is None else torch.as_tensor(valid_mask, dtype=torch.bool, device=motion.device))
    if valid.shape != motion.shape[:-1]:
        raise ValueError('Validity mask shape differs from motion')
    if not torch.isfinite(motion[valid]).all():
        raise ValueError('Non-finite valid evaluator motion')
    safe = torch.where(valid[..., None], motion, t_pose(motion.device, motion.dtype))
    relative_motion = safe.clone()
    relative_motion[..., 4:7] = 0
    relative = forward_kinematics(relative_motion)
    joint_velocity = torch.zeros_like(relative)
    root_velocity = torch.zeros_like(safe[..., 4:7])
    pairs = valid[..., 1:] & valid[..., :-1]
    joint_velocity[..., 1:, :, :] = (relative[..., 1:, :, :] - relative[..., :-1, :, :]) * fps * pairs[..., None, None]
    root_velocity[..., 1:, :] = (safe[..., 1:, 4:7] - safe[..., :-1, 4:7]) * fps * pairs[..., None]
    descriptor = torch.cat((relative.flatten(-2), joint_velocity.flatten(-2),
                            safe[..., 7:], root_velocity, safe[..., :4]), dim=-1)
    return torch.where(valid[..., None], descriptor, torch.zeros_like(descriptor))


def extract_kin_seq(motion, valid, fps=30, max_len=120):
    """Extract [max_len, 295] root-relative kinematic sequence padded/truncated to max_len."""
    feats = kinematic_features(
        torch.as_tensor(motion, dtype=torch.float32),
        torch.as_tensor(valid, dtype=torch.bool),
        fps=fps,
    )
    if len(feats) >= max_len:
        feats = feats[:max_len]
    else:
        feats = F.pad(feats, (0, 0, 0, max_len - len(feats)))
    return feats.numpy().astype(np.float32)


class AlignmentNet(nn.Module):
    def __init__(self, din, dt, dim=256):
        super().__init__()
        self.c1 = nn.Conv1d(din, 96, 5, stride=2, padding=2)
        self.c2 = nn.Conv1d(96, 128, 5, stride=2, padding=2)
        self.gru = nn.GRU(128, 96, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.att = nn.Linear(192, 4)
        self.mp = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.35), nn.Linear(768, dim))
        self.tp = nn.Sequential(nn.LayerNorm(dt), nn.Dropout(0.35), nn.Linear(dt, dim))
        self.lt = nn.Parameter(torch.tensor(math.log(0.07)))

    def em(self, x):
        h = F.gelu(self.c2(F.gelu(self.c1(x.transpose(1, 2))))).transpose(1, 2)
        h, _ = self.gru(h)
        w = self.att(h).softmax(1)
        return F.normalize(self.mp(torch.einsum('bth,btd->bhd', w, h).flatten(1)), dim=-1)

    def et(self, t):
        return F.normalize(self.tp(t), dim=-1)


class EmotionNet(nn.Module):
    def __init__(self, din, num_classes=5):
        super().__init__()
        self.c1 = nn.Conv1d(din, 96, 5, stride=2, padding=2)
        self.c2 = nn.Conv1d(96, 128, 5, stride=2, padding=2)
        self.gru = nn.GRU(128, 96, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.att = nn.Linear(192, 4)
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.35), nn.Linear(768, num_classes))

    def forward(self, x):
        h = F.gelu(self.c2(F.gelu(self.c1(x.transpose(1, 2))))).transpose(1, 2)
        h, _ = self.gru(h)
        w = self.att(h).softmax(1)
        return self.head(torch.einsum('bth,btd->bhd', w, h).flatten(1))


def find_default_evaluator_checkpoint(data_root=None):
    """Locate evaluators/kids_seg_evaluators.pt automatically when extracted at standard paths."""
    candidates = [
        Path.cwd() / DEFAULT_EVALUATOR_REL,
        Path(__file__).resolve().parents[1] / DEFAULT_EVALUATOR_REL,
    ]
    if data_root is not None:
        root = Path(data_root)
        candidates.extend([
            root / DEFAULT_EVALUATOR_REL,
            root.parent / DEFAULT_EVALUATOR_REL,
            root.parent.parent / DEFAULT_EVALUATOR_REL,
        ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def find_text_features(ckpt_path, data_root=None):
    """Locate precomputed evaluator text features alongside the checkpoint or dataset."""
    ckpt = Path(ckpt_path)
    dirs = [ckpt.parent, ckpt.resolve().parent]
    if data_root is not None:
        root = Path(data_root)
        dirs.extend([root, root / 'evaluators', root.parent, root.resolve(), root.resolve() / 'evaluators'])
    for directory in dirs:
        for filename in TEXT_FEATURE_CANDIDATES:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
    return None


def load_text_feature_lookup(text_features_path):
    """Load sample_name -> evaluator text embedding lookup from .npz."""
    lookup = {}
    with np.load(text_features_path, allow_pickle=False) as archive:
        if 'names' in archive and 'clip_l14' in archive and 'mpnet' in archive:
            names, clip, mpnet = archive['names'], archive['clip_l14'], archive['mpnet']
            for i, name in enumerate(names):
                lookup[str(name)] = np.concatenate((clip[i], mpnet[i]), axis=0).astype(np.float32)
        elif 'sample_names' in archive and 'text_features' in archive:
            names, feats = archive['sample_names'], archive['text_features']
            for i, name in enumerate(names):
                lookup[str(name)] = np.asarray(feats[i], dtype=np.float32)
        else:
            raise ValueError(f'Unrecognized evaluator text feature keys in {text_features_path}: {archive.files}')
    return lookup


def load_frozen_evaluators(ckpt_path, device='cpu'):
    """Load frozen AlignmentNet, EmotionNet, and train-split feature normalizers."""
    saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    for key in ('align', 'emotion', 'mu', 'sd', 'tmu', 'tsd'):
        if key not in saved:
            raise ValueError(f'Evaluator checkpoint {ckpt_path} is missing required key: {key}')
    mu = np.asarray(saved['mu'], dtype=np.float32)
    sd = np.asarray(saved['sd'], dtype=np.float32)
    tmu = np.asarray(saved['tmu'], dtype=np.float32)
    tsd = np.asarray(saved['tsd'], dtype=np.float32)
    dev = torch.device(device)
    dim = int(saved['align']['mp.2.weight'].shape[0]) if 'mp.2.weight' in saved['align'] else 256
    num_classes = int(saved['emotion']['head.2.weight'].shape[0]) if 'head.2.weight' in saved['emotion'] else 5
    align = AlignmentNet(int(mu.shape[-1]), int(tmu.shape[-1]), dim=dim).to(dev)
    emotion = EmotionNet(int(mu.shape[-1]), num_classes=num_classes).to(dev)
    align.load_state_dict(saved['align'], strict=True)
    emotion.load_state_dict(saved['emotion'], strict=True)
    align.eval()
    emotion.eval()

    def norm_kin(x):
        return ((x - mu) / sd).clip(-10.0, 10.0).astype(np.float32)

    def norm_text(t):
        return ((t - tmu) / tsd).astype(np.float32)

    return align, emotion, norm_kin, norm_text, dev


def extract_evaluator_features(
    ckpt_path,
    data_root,
    manifest,
    entries,
    prediction_dir=None,
    text_features_path=None,
    device='cpu',
):
    """Run frozen AlignmentNet and EmotionNet on split motions and return alignment arrays."""
    ckpt_path = Path(ckpt_path)
    root = Path(data_root)
    tf_path = Path(text_features_path) if text_features_path else find_text_features(ckpt_path, root)
    if tf_path is None or not tf_path.is_file():
        raise FileNotFoundError(
            f'Evaluator text features not found alongside {ckpt_path}; '
            f'expected one of {TEXT_FEATURE_CANDIDATES} or pass --evaluator-text-features'
        )
    text_lookup = load_text_feature_lookup(tf_path)
    align, emotion_net, norm_kin, norm_text, dev = load_frozen_evaluators(ckpt_path, device=device)
    fps = int(manifest.get('fps', 30))

    names, kins, texts, emotions = [], [], [], []
    pred_root = Path(prediction_dir) if prediction_dir is not None else None
    for entry in entries:
        name = entry['name']
        if name not in text_lookup:
            raise KeyError(f'Missing evaluator text feature for sample: {name}')
        with np.load(root / entry['path'], allow_pickle=False) as gt_file:
            valid = gt_file['valid_mask'].astype(bool)
            emo = int(np.bincount(gt_file['emotion'][valid]).argmax())
            if pred_root is None:
                motion = gt_file['motion'].astype(np.float32)
            else:
                with np.load(pred_root / (name + '.npz'), allow_pickle=False) as pred_file:
                    motion = pred_file['motion'].astype(np.float32)[:len(valid)]
        names.append(name)
        kins.append(extract_kin_seq(motion, valid[:len(motion)], fps=fps))
        texts.append(text_lookup[name])
        emotions.append(emo)

    kin_arr = np.stack(kins)
    text_arr = np.stack(texts)
    emo_arr = np.asarray(emotions, dtype=np.int64)
    with torch.no_grad():
        kin_t = torch.from_numpy(norm_kin(kin_arr)).to(dev)
        text_t = torch.from_numpy(norm_text(text_arr)).to(dev)
        zm = align.em(kin_t).cpu().numpy()
        zt = align.et(text_t).cpu().numpy()
        emo_logits = emotion_net(kin_t).cpu().numpy()
    return {
        'sample_names': np.asarray(names),
        'dance_embeddings': zm,
        'lyric_embeddings': zt,
        'emotion_logits': emo_logits,
        'emotion_targets': emo_arr,
    }
