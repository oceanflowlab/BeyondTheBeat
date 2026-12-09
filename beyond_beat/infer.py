"""Two-stage dance generation with decoupled CFG and optional SavGol smoothing."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .data import Normalizer, compute_beat_features, _load_music
from .diffusion import StageDiffusion
from .geometry import forward_kinematics, rotation_6d_to_matrix, smooth_motion_savgol

OPTIMIZATION_ONLY_KEYS = {
    'learning_rate', 'weight_decay', 'ema_decay', 'seed', 'guidance',
    'position_weight', 'velocity_weight', 'foot_weight', 'recon_weight',
    'motion_vel_weight', 'snr_weight_mode', 'snr_gamma', 'snr_min_weight',
    'anchor_noise_std', 'balanced_emotion',
}


def load_stage(path, device='cpu', ema=True):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    config = Config(**checkpoint['config'])
    normalizer = Normalizer()
    normalizer.load_state_dict(checkpoint['normalizer'])
    model = StageDiffusion(config, checkpoint['stage'], normalizer)
    model.load_state_dict(checkpoint['ema'] if ema else checkpoint['model'])
    return model.to(device).eval()


def _extract_beats(file, n, config):
    if 'beats' in file:
        beats = np.asarray(file['beats'], dtype=bool)
    elif 'music' in file and file['music'].shape[-1] == 35:
        beats = np.asarray(file['music'][:, 34] > 0.5, dtype=bool)
    else:
        beats = np.zeros(n, dtype=bool)
    if beats.shape != (n,):
        raise ValueError('beats must match sequence frame count')
    return torch.from_numpy(compute_beat_features(beats))


def load_conditions(path, config, music_source_dir=None, entry=None):
    with np.load(path, allow_pickle=False) as file:
        # Deliberately never read motion, GT contact, camera or GT-validity arrays.
        result = {key: torch.from_numpy(file[key].copy()) for key in ('semantic', 'emotion', 'motif_mask')}
        music = _load_music(file, music_source_dir, entry)
        result['music'] = torch.from_numpy(music.copy())
        n = len(result['emotion'])
        if config.use_beat_features:
            result['beat_features'] = _extract_beats(file, n, config)
        timing = str(file['timing_source'].item()) if 'timing_source' in file else 'user_provided'
    if n < 1 or result['semantic'].shape != (n, config.semantic_dim) or result['music'].shape != (n, config.music_dim):
        raise ValueError('Invalid time-aligned conditioning dimensions')
    if result['motif_mask'].shape != (n,) or result['motif_mask'].dtype != torch.bool:
        raise ValueError('Provide an explicit boolean motif_mask')
    if result['emotion'].dtype not in (torch.int32, torch.int64) or not ((result['emotion'] >= 0) & (result['emotion'] < 5)).all():
        raise ValueError('Unknown emotion id')
    if not torch.isfinite(result['semantic']).all() or not torch.isfinite(result['music']).all():
        raise ValueError('Non-finite conditions')
    return result, timing


class TwoStageGenerator:
    def __init__(self, motif, completion):
        if motif.stage != 'motif' or completion.stage != 'completion':
            raise ValueError('Wrong checkpoint stages')
        m_cfg = {k: v for k, v in asdict(motif.config).items() if k not in OPTIMIZATION_ONLY_KEYS}
        c_cfg = {k: v for k, v in asdict(completion.config).items() if k not in OPTIMIZATION_ONLY_KEYS}
        if m_cfg != c_cfg:
            raise ValueError('Stage architectural configurations differ')
        for name in ('minimum', 'maximum'):
            if not torch.equal(getattr(motif.normalizer, name), getattr(completion.normalizer, name)):
                raise ValueError('Stage motion normalizers differ')
        self.motif = motif
        self.completion = completion
        self.config = motif.config

    def window(self, conditions, start, end):
        size = self.config.frames
        device = next(self.motif.parameters()).device
        result = {}
        for key, value in conditions.items():
            padded = torch.zeros((1, size, *value.shape[1:]), dtype=value.dtype, device=device)
            padded[0, :end - start] = value[start:end].to(device)
            result[key] = padded
        result['valid_mask'] = torch.arange(size, device=device)[None, :] < (end - start)
        return result

    @torch.no_grad()
    def generate(self, conditions, overlap=30, motif_guidance=None, completion_guidance=None):
        if not 0 <= overlap < self.config.frames:
            raise ValueError('Overlap must be smaller than a generation window')
        n = len(conditions['emotion'])
        device = next(self.motif.parameters()).device
        motifs = self.motif.normalizer.placeholder().expand(n, -1).clone()
        for start in range(0, n, self.config.frames):
            end = min(n, start + self.config.frames)
            batch = self.window(conditions, start, end)
            if batch['motif_mask'].any():
                motifs[start:end] = self.motif.sample(batch, guidance=motif_guidance)[0, :end - start]
        output = motifs.clone()
        start = 0
        while start < n:
            end = min(n, start + self.config.frames)
            batch = self.window(conditions, start, end)
            anchors = self.motif.normalizer.placeholder().expand(1, self.config.frames, -1).clone()
            anchors[0, :end - start] = motifs[start:end]
            known = batch['motif_mask'].clone()
            if start:
                count = min(overlap, end - start)
                anchors[0, :count] = output[start:start + count]
                known[0, :count] = True
            generated = self.completion.sample(batch, anchors, known, guidance=completion_guidance)
            output[start:end] = generated[0, :end - start]
            if end == n:
                break
            start = end - overlap
        mask = conditions['motif_mask'].to(device)
        if not torch.equal(output[mask], motifs[mask]):
            raise AssertionError('Completion changed generated motifs')
        return self.motif.normalizer.denormalize(output), self.motif.normalizer.denormalize(motifs)


def _save_prediction(path, motion, motifs, motif_mask, fps, root_sg_window=0, rot_sg_window=0):
    motion_np = motion.cpu().numpy().astype(np.float32)
    motifs_np = motifs.cpu().numpy().astype(np.float32)
    mask_np = motif_mask.cpu().numpy() if torch.is_tensor(motif_mask) else np.asarray(motif_mask, dtype=bool)
    preserved_raw = bool(np.array_equal(motion_np[mask_np], motifs_np[mask_np]))
    if root_sg_window >= 3 or rot_sg_window >= 3:
        motion_np = smooth_motion_savgol(motion_np, root_window=root_sg_window, rot_window=rot_sg_window)
    motion_t = torch.from_numpy(motion_np)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as file:
        np.savez_compressed(
            file,
            motion=motion_np,
            motif_motion=motifs_np,
            motif_mask=mask_np,
            joints=forward_kinematics(motion_t).cpu().numpy(),
            rotation_matrices=rotation_6d_to_matrix(motion_t[:, 7:].reshape(-1, 24, 6)).cpu().numpy(),
            fps=np.array(fps),
        )
    temporary.replace(path)
    return preserved_raw


def infer(args):
    torch.set_num_threads(args.cpu_threads)
    if args.device.startswith('cuda') and args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    motif = load_stage(args.motif_checkpoint, args.device)
    completion = load_stage(args.completion_checkpoint, args.device)
    generator = TwoStageGenerator(motif, completion)

    if args.conditions:
        if not args.output:
            raise ValueError('--output is required with --conditions')
        torch.manual_seed(args.seed)
        conditions, timing = load_conditions(args.conditions, motif.config)
        motion, motifs = generator.generate(
            conditions, overlap=args.overlap,
            motif_guidance=args.motif_guidance, completion_guidance=args.completion_guidance,
        )
        if not torch.isfinite(motion).all():
            raise FloatingPointError('Non-finite sampled motion')
        preserved = _save_prediction(
            args.output, motion, motifs, conditions['motif_mask'], motif.config.fps,
            root_sg_window=args.root_sg_window, rot_sg_window=args.rot_sg_window,
        )
        metadata = dict(
            frames=len(motion), seed=args.seed, motif_timing_source=timing,
            ground_truth_pose_input=False, motif_frames=int(conditions['motif_mask'].sum()),
            motif_guidance=args.motif_guidance, completion_guidance=args.completion_guidance,
            root_sg_window=args.root_sg_window, rot_sg_window=args.rot_sg_window,
            motif_preserved_exactly_before_postprocess=preserved,
        )
        Path(args.output).with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(json.dumps(metadata))
        return metadata

    if not args.data or not args.output_dir:
        raise ValueError('Provide either (--conditions and --output) or (--data and --output-dir)')
    root = Path(args.data)
    manifest = json.loads((root / 'manifest.json').read_text())
    entries = [e for e in manifest['samples'] if e['split'] == args.split]
    if not entries:
        raise ValueError(f'No samples in split {args.split}')
    music_source = manifest.get('music_source_dir')
    if music_source is not None and not Path(music_source).is_absolute():
        music_source = root / music_source
    out_root = Path(args.output_dir)
    summary = dict(split=args.split, samples=len(entries), seeds={})
    for seed in args.seeds:
        torch.manual_seed(seed)
        if args.device.startswith('cuda') and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seed_dir = out_root / f'seed_{seed}'
        seed_dir.mkdir(parents=True, exist_ok=True)
        all_preserved = True
        for entry in entries:
            conditions, _ = load_conditions(root / entry['path'], motif.config, music_source, entry)
            motion, motifs = generator.generate(
                conditions, overlap=args.overlap,
                motif_guidance=args.motif_guidance, completion_guidance=args.completion_guidance,
            )
            if not torch.isfinite(motion).all():
                raise FloatingPointError('Non-finite sampled motion: ' + entry['name'])
            preserved = _save_prediction(
                seed_dir / (entry['name'] + '.npz'), motion, motifs, conditions['motif_mask'],
                motif.config.fps, root_sg_window=args.root_sg_window, rot_sg_window=args.rot_sg_window,
            )
            all_preserved = all_preserved and preserved
        summary['seeds'][str(seed)] = dict(
            prediction_dir=str(seed_dir), samples=len(entries),
            motif_preserved_exactly_before_postprocess=all_preserved,
        )
    (out_root / 'inference_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary))
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--motif-checkpoint', required=True)
    parser.add_argument('--completion-checkpoint', required=True)
    parser.add_argument('--conditions', help='Single-song condition .npz built via prepare_conditions.py')
    parser.add_argument('--output', help='Output .npz path for single-song mode')
    parser.add_argument('--data', help='Prepared dataset directory for split batch inference')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--output-dir', help='Output directory for split batch inference')
    parser.add_argument('--seeds', nargs='+', type=int, default=[1234])
    parser.add_argument('--seed', type=int, default=1234, help='Random seed for single-song mode')
    parser.add_argument('--motif-guidance', type=float, default=3.5, help='Stage 1 CFG weight')
    parser.add_argument('--completion-guidance', type=float, default=1.0, help='Stage 2 CFG weight')
    parser.add_argument('--root-sg-window', type=int, default=0, help='Optional SavGol window on root XYZ (e.g. 11)')
    parser.add_argument('--rot-sg-window', type=int, default=0, help='Optional SavGol window on 6D rotations (e.g. 7)')
    parser.add_argument('--overlap', type=int, default=30)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--cpu-threads', type=int, default=4)
    return parser


def main(argv=None):
    infer(build_parser().parse_args(argv))


if __name__ == '__main__':
    main()
