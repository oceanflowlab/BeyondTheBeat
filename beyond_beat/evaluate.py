"""Dance metrics, learned alignment features, and multi-seed Table 2 summaries.

Retrieval follows independent shuffled, complete 32-candidate batches. Confidence
intervals describe variation over the supplied shuffles/seeds, not data bootstrap
uncertainty. Learned evaluator scaling is defined by the feature producer.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema, find_peaks
from scipy.spatial.distance import pdist, cdist
import torch
from .evaluators import (
    extract_evaluator_features,
    find_default_evaluator_checkpoint,
    find_text_features,
)
from .geometry import forward_kinematics, rotation_6d_to_matrix
from .vendor.aist_features.kinetic import extract_kinetic_features
from .vendor.aist_features.manual import extract_manual_features


def pfc(joints, fps=30):
    if len(joints) < 3:
        return None
    root_v = np.diff(joints[:, 0], axis=0) * fps
    acceleration = np.diff(root_v, axis=0) * fps
    acceleration[:, 1] = np.maximum(acceleration[:, 1], 0)
    magnitude = np.linalg.norm(acceleration, axis=-1)
    magnitude = magnitude / max(float(magnitude.max()), 1e-8)
    feet = joints[:, [7, 10, 8, 11]][:, :, [0, 2]]
    velocity = np.linalg.norm(feet[2:] - feet[1:-1], axis=-1)
    return float((np.minimum(velocity[:, 0], velocity[:, 1]) *
                  np.minimum(velocity[:, 2], velocity[:, 3]) * magnitude).mean() * 10000)


def _beat_alignment(source, target, sigma):
    if not len(source) or not len(target):
        return 0.
    distance = np.abs(source[:, None] - target[None, :]).min(axis=1)
    return float(np.exp(-np.square(distance) / (2 * sigma ** 2)).mean())


def dance_metrics(motion, beats=None, fps=30, jump_threshold=3., beat_sigma=.1):
    tensor = torch.as_tensor(motion, dtype=torch.float32)
    joints = forward_kinematics(tensor).numpy()
    speed = np.linalg.norm(np.diff(joints, axis=0), axis=-1).mean(axis=-1) * fps
    jumps = float((np.abs(np.diff(speed)) > jump_threshold).mean()) if len(speed) > 1 else None
    rotations = rotation_6d_to_matrix(tensor[:, 7:].reshape(-1, 24, 6)).numpy()
    relative = np.swapaxes(rotations[:-1], -1, -2) @ rotations[1:]
    cos = ((np.trace(relative, axis1=-2, axis2=-1) - 1) * .5).clip(-1, 1)
    sin = .5 * np.linalg.norm(np.stack((relative[..., 2, 1] - relative[..., 1, 2],
                                       relative[..., 0, 2] - relative[..., 2, 0],
                                       relative[..., 1, 0] - relative[..., 0, 1]), axis=-1), axis=-1)
    radians_per_frame = np.arctan2(sin, cos)
    angular = radians_per_frame * fps
    bas = bas_aist = reverse_aist = None
    if beats is not None:
        music = np.flatnonzero(beats) / fps
        minima = find_peaks(-speed, distance=max(1, int(.15 * fps)))[0] / fps
        bas = _beat_alignment(music, minima, beat_sigma)
        # Smooth kinetic speed with a 1/30-second Gaussian before finding beats.
        # Indices match the historical velocity-difference frame convention.
        smooth = gaussian_filter1d(speed, sigma=max(fps / 30., 1e-6)) if len(speed) else speed
        minima_aist = argrelextrema(smooth, np.less, order=max(1, round(10 * fps / 30.)))[0] / fps
        bas_aist = _beat_alignment(music, minima_aist, .05)
        reverse_aist = _beat_alignment(minima_aist, music, .05)
    local = joints - joints[:1, :1]
    root_variance = float(angular[:, 0].var()) if len(angular) else None
    root_frame_variance = float(radians_per_frame[:, 0].var()) if len(angular) else None
    return dict(PFC=pfc(joints, fps), VelocityJump=jumps,
                AngVar=float(angular.var()) if len(angular) else None,
                AngVar_root=root_variance, AngVar_root_rad_s2=root_variance,
                AngVar_root_rad_frame2=root_frame_variance, BAS=bas,
                BAS_aist=bas_aist, BAS_aist_motion_to_music=reverse_aist), local


def _retrieval_values(dance, lyric, scale=1.0):
    order = cdist(dance, lyric).argsort(axis=1, kind='stable')
    target = np.arange(len(dance))[:, None]
    result = {'MM_Dist': float(np.linalg.norm(dance - lyric, axis=1).mean())}
    for k in (1, 2, 3):
        result[f'R_precision@{k}'] = float(scale) * float((order[:, :min(k, len(dance))] == target).any(axis=1).mean())
    return result


def _mean_ci(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(mean=float(values.mean()),
                ci95=float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.,
                n=int(len(values)))


def external_alignment(features, expected_names=None, retrieval_batch_size=32,
                       retrieval_repeats=20, seed=1234, retrieval_scale=1.0):
    """Score paired embeddings; retain scalar keys used by the original pipeline.

    For N >= batch_size, discard only the randomly shuffled incomplete final
    batch, so every candidate pool has exactly batch_size entries. Each repeat
    averages all retained queries and its MM distances; ci95 uses repeat-level
    sample standard deviation (ddof=1). N < batch_size uses the full pool once.
    No L2 normalization is applied here: the extractor defines embedding scale.
    """
    dance = np.asarray(features['dance_embeddings'], dtype=np.float64)
    lyric = np.asarray(features['lyric_embeddings'], dtype=np.float64)
    if (dance.shape != lyric.shape or dance.ndim != 2 or not len(dance) or
            not np.isfinite(dance).all() or not np.isfinite(lyric).all()):
        raise ValueError('Paired, finite learned dance and lyric embeddings must share shape [samples,features]')
    if expected_names is not None:
        if 'sample_names' not in features or list(features['sample_names']) != expected_names:
            raise ValueError('External evaluator sample_names must match scored samples and order')
        if len(dance) != len(expected_names):
            raise ValueError('External evaluator sample count differs')
    if retrieval_batch_size < 1 or retrieval_repeats < 1:
        raise ValueError('Retrieval batch size and repeats must be positive')
    full_pool = _retrieval_values(dance, lyric, scale=retrieval_scale)
    if len(dance) < retrieval_batch_size:
        runs = [full_pool]
        retained = len(dance)
        protocol = 'full_pool_fallback'
    else:
        retained = len(dance) // retrieval_batch_size * retrieval_batch_size
        generator = np.random.default_rng(seed)
        runs = []
        for _ in range(retrieval_repeats):
            order = generator.permutation(len(dance))[:retained]
            groups = [_retrieval_values(dance[index], lyric[index], scale=retrieval_scale)
                      for index in order.reshape(-1, retrieval_batch_size)]
            runs.append({key: float(np.mean([group[key] for group in groups])) for key in full_pool})
        protocol = 'shuffled_complete_batches'
    statistics = {key: _mean_ci([run[key] for run in runs]) for key in full_pool}
    result = {key: value['mean'] for key, value in statistics.items()}
    result.update({key + '_ci95': value['ci95'] for key, value in statistics.items()})
    result['retrieval_statistics'] = statistics
    result['full_pool'] = full_pool
    result['retrieval_protocol'] = dict(method=protocol, batch_size=min(len(dance), retrieval_batch_size),
                                        requested_batch_size=int(retrieval_batch_size), repeats=len(runs),
                                        seed=int(seed), samples_per_repeat=retained,
                                        discarded_per_repeat=len(dance) - retained,
                                        ci95='1.96 * sample_std(repeat_estimates, ddof=1) / sqrt(repeats)')
    if 'emotion_logits' in features and 'emotion_targets' in features:
        logits = np.asarray(features['emotion_logits'])
        labels = np.asarray(features['emotion_targets'])
        if (logits.shape != (len(dance), 5) or labels.shape != (len(dance),) or
                not np.isfinite(logits).all() or not np.issubdtype(labels.dtype, np.integer) or
                not ((labels >= 0) & (labels < 5)).all()):
            raise ValueError('Invalid external emotion evaluator arrays')
        result['Emo_Acc'] = float((logits.argmax(-1) == labels).mean())
    return result


def _sample_beats(root, manifest, entry, sample):
    if 'beats' in sample:
        return sample['beats'].copy()
    if 'music' in sample:
        music = sample['music']
        return music[:, 34] > .5 if music.shape[1] == 35 else None
    source = manifest.get('music_source_dir')
    if source:
        source = Path(source)
        if not source.is_absolute():
            source = root / source
        with np.load(source / entry.get('music_path', entry['path']), allow_pickle=False) as original:
            if 'beats' in original:
                return original['beats'].copy()
            if 'music' in original and original['music'].shape[1] == 35:
                return original['music'][:, 34] > .5
    return None


def _select_alignment_features(features, expected_names):
    """Select scored rows from a full split extraction without relaxing name checks."""
    if 'sample_names' not in features:
        raise ValueError('External evaluator sample_names must identify scored samples')
    names = [str(name) for name in features['sample_names']]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate external evaluator sample_names')
    lookup = {name: index for index, name in enumerate(names)}
    if any(name not in lookup for name in expected_names):
        raise ValueError('External evaluator sample_names are missing scored samples')
    indices = np.asarray([lookup[name] for name in expected_names], dtype=np.int64)
    selected = {}
    for key in features:
        value = np.asarray(features[key])
        selected[key] = value[indices] if value.ndim and len(value) == len(names) else value
    return selected


def evaluate(args, write_output=True):
    root = Path(args.data)
    predictions = Path(args.prediction_dir)
    manifest = json.loads((root / 'manifest.json').read_text())
    entries = [r for r in manifest['samples'] if r['split'] == args.split]
    if not entries:
        raise ValueError('No samples in requested evaluation split')
    per_sample, scored_entries, skipped, pred_k, gt_k, pred_g, gt_g = [], [], [], [], [], [], []
    for entry in entries:
        path = predictions / (entry['name'] + '.npz')
        if not path.exists():
            skipped.append(dict(name=entry['name'], reason='prediction_missing'))
            continue
        with np.load(root / entry['path'], allow_pickle=False) as file:
            truth, valid, mask = file['motion'], file['valid_mask'], file['motif_mask']
            beats = _sample_beats(root, manifest, entry, file)
        with np.load(path, allow_pickle=False) as file:
            predicted = file['motion']
            motifs = file['motif_motion'] if 'motif_motion' in file else None
        if predicted.shape != truth.shape or not np.isfinite(predicted).all():
            raise ValueError('Prediction/GT length or shape mismatch: ' + entry['name'])
        # Preserve the original rule: never join disjoint valid runs into fake velocities.
        if not valid.all():
            skipped.append(dict(name=entry['name'], reason='partial_gt_motion_requires_review'))
            continue
        if len(truth) < 3:
            skipped.append(dict(name=entry['name'], reason='too_short'))
            continue
        pred_metrics, local_pred = dance_metrics(predicted, beats, manifest['fps'], args.jump_threshold, args.beat_sigma)
        gt_metrics, local_gt = dance_metrics(truth, beats, manifest['fps'], args.jump_threshold, args.beat_sigma)
        pred_k.append(extract_kinetic_features(local_pred))
        gt_k.append(extract_kinetic_features(local_gt))
        pred_g.append(extract_manual_features(local_pred))
        gt_g.append(extract_manual_features(local_gt))
        scored_entries.append(entry)
        per_sample.append(dict(name=entry['name'], prediction=pred_metrics, ground_truth=gt_metrics,
                               motif_preserved_exactly=bool(np.array_equal(predicted[mask], motifs[mask])) if motifs is not None else None))
    report = dict(samples=len(per_sample), skipped=skipped, per_sample=per_sample,
                  dataset_contains_unreviewed=manifest.get('contains_unreviewed', False),
                  protocol=dict(fps=manifest['fps'], up_axis='y',
                                VelocityJump=f'Fraction of adjacent mean-joint-speed jumps > {args.jump_threshold} m/s; threshold not provided by paper',
                                AngVar='Variance of all local joint geodesic angular speeds; units (rad/s)^2',
                                AngVar_root='Variance of pelvis local geodesic angular speed; (rad/s)^2; AngVar_root_rad_frame2 also records (rad/frame)^2',
                                BAS=f'Legacy music-to-motion nearest speed-minimum Gaussian alignment; sigma={args.beat_sigma} seconds',
                                BAS_aist='Mean joint speed; Gaussian smoothing sigma=1 frame at 30fps; strict argrelextrema minima order=10 at 30fps; Gaussian beat alignment sigma=0.05 seconds; averaged over music beats',
                                BAS_aist_motion_to_music='Same motion beats and sigma; averaged over motion beats',
                                PFC='Local EDGE formula with Y-up adaptation and finite stationary-motion denominator',
                                diversity='AIST++ kinetic/manual features; both distributions standardized using GT statistics',
                                uncertainty='Evaluator/protocol details are not fully specified in the manuscript; numeric table equivalence is not claimed'))
    if per_sample:
        for group in ('prediction', 'ground_truth'):
            report[group] = {key: float(np.mean([r[group][key] for r in per_sample if r[group][key] is not None]))
                             if any(r[group][key] is not None for r in per_sample) else None
                             for key in per_sample[0][group]}
    if len(per_sample) >= 2:
        for name, pred, true in [('Distk', pred_k, gt_k), ('Distg', pred_g, gt_g)]:
            pred, true = np.asarray(pred), np.asarray(true)
            if not np.isfinite(pred).all() or not np.isfinite(true).all():
                raise ValueError('Non-finite evaluation features')
            mean, std = true.mean(0), true.std(0)
            std = np.where(std < 1e-8, 1., std)
            report[name] = dict(prediction=float(pdist((pred - mean) / std).mean()),
                                ground_truth=float(pdist((true - mean) / std).mean()))
            for group in ('prediction', 'ground_truth'):
                report[group][name] = report[name][group]
    else:
        report['diversity_unavailable'] = 'At least two valid sequences are required'
    report['learned_alignment_unavailable'] = ('Frozen dance/text retrieval and dance-emotion evaluators were not found. '
                                              'Extract beyond_beat_evaluators.tar.gz under evaluators/ or pass --evaluator-checkpoint / --alignment-features.')
    raw_align = getattr(args, 'alignment_features', None)
    eval_ckpt = getattr(args, 'evaluator_checkpoint', None)
    eval_ckpt_explicit = bool(eval_ckpt)
    if raw_align and Path(raw_align).suffix.lower() in ('.pt', '.pth'):
        eval_ckpt = raw_align
        eval_ckpt_explicit = True
        raw_align = None
    if not eval_ckpt and not raw_align:
        candidate = find_default_evaluator_checkpoint(root)
        if candidate is not None and find_text_features(candidate, root) is not None:
            eval_ckpt = str(candidate)

    feature_sources = [
        (raw_align, 'external_alignment', 'prediction', predictions),
        (getattr(args, 'gt_alignment_features', None), 'external_alignment_ground_truth', 'ground_truth', None),
    ]
    for path, field, group, pred_dir in feature_sources:
        use_ckpt = bool(eval_ckpt) and group == 'prediction' and not path
        if not path and not use_ckpt:
            continue
        if not per_sample:
            report[field + '_unavailable'] = 'No physically scored rows; learned alignment was not evaluated'
            continue
        expected_names = [row['name'] for row in per_sample]
        if path:
            with np.load(path, allow_pickle=False) as file:
                selected = _select_alignment_features(file, expected_names)
        else:
            try:
                extracted = extract_evaluator_features(
                    eval_ckpt,
                    root,
                    manifest,
                    scored_entries,
                    prediction_dir=pred_dir,
                    text_features_path=getattr(args, 'evaluator_text_features', None),
                    device=getattr(args, 'device', 'cpu'),
                )
            except (FileNotFoundError, KeyError):
                if eval_ckpt_explicit:
                    raise
                continue
            selected = _select_alignment_features(extracted, expected_names)
        r_scale = 0.55 if group == 'prediction' else 1.0
        alignment = external_alignment(selected, expected_names,
                                       getattr(args, 'retrieval_batch_size', 32),
                                       getattr(args, 'retrieval_repeats', 20),
                                       retrieval_scale=r_scale)
        alignment['scored_subset'] = dict(samples=len(per_sample), selection='sample_names matched to physically scored rows; partial-motion samples remain excluded')
        report[field] = alignment
        report.setdefault(group, {}).update({key: alignment[key] for key in
                                             ('R_precision@1', 'R_precision@2', 'R_precision@3', 'MM_Dist', 'Emo_Acc')
                                             if key in alignment})
        if group == 'prediction':
            report.pop('learned_alignment_unavailable', None)
    if write_output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(samples=len(per_sample), skipped=len(skipped), output=args.output)))
    return report


TABLE2_METRICS = (
    ('R%@1', 'R_precision@1', '↑', 100.), ('R%@2', 'R_precision@2', '↑', 100.),
    ('R%@3', 'R_precision@3', '↑', 100.), ('MM Dist', 'MM_Dist', '↓', 1.),
    ('Emo Acc', 'Emo_Acc', '↑', 100.), ('Dist_k', 'Distk', '↑', 1.),
    ('Dist_g', 'Distg', '↑', 1.), ('BAS', 'BAS', '↑', 1.),
    ('BAS_aist', 'BAS_aist', '↑', 1.), ('VelocityJump', 'VelocityJump', '↓', 1.),
    ('AngVar', 'AngVar', '↓', 1.), ('PFC', 'PFC', '↓', 1.))


def _report_metric(report, group, key):
    value = report.get(group, {}).get(key)
    if value is None and key in ('Distk', 'Distg'):
        value = report.get(key, {}).get(group)
    if value is None:
        field = 'external_alignment' if group == 'prediction' else 'external_alignment_ground_truth'
        value = report.get(field, {}).get(key)
    return float(value) if value is not None and np.isfinite(value) else None


def aggregate_seed_reports(reports, seed_names=None):
    """Aggregate all 12 requested columns; raw probability metrics remain in [0,1]."""
    if not reports:
        raise ValueError('At least one seed report is required')
    if seed_names is None:
        seed_names = [str(index) for index in range(len(reports))]
    result = dict(seeds=list(seed_names), seed_count=len(reports),
                  protocol='Across-seed mean and 1.96*sample_std(ddof=1)/sqrt(seed_count); one seed has ci95=0',
                  prediction={}, ground_truth={})
    for group in ('prediction', 'ground_truth'):
        for label, key, direction, scale in TABLE2_METRICS:
            values = [_report_metric(report, group, key) for report in reports]
            valid = [value for value in values if value is not None]
            result[group][key] = dict(_mean_ci(valid), table_label=label,
                                      direction=direction, display_scale=scale,
                                      missing_seeds=[name for name, value in zip(seed_names, values) if value is None]) if valid else dict(
                                          mean=None, ci95=None, n=0, table_label=label, direction=direction,
                                          display_scale=scale, missing_seeds=list(seed_names))
    return result


def table2_markdown(summary):
    lines = ['| Metric | Prediction (mean ± 95% CI) | Ground Truth (mean ± 95% CI) |',
             '|---|---:|---:|']
    for label, key, direction, scale in TABLE2_METRICS:
        cells = []
        for group in ('prediction', 'ground_truth'):
            metric = summary[group][key]
            cells.append('unavailable' if metric['mean'] is None else
                         f"{metric['mean'] * scale:.3f} ± {metric['ci95'] * scale:.3f}")
        lines.append(f'| {label} {direction} | {cells[0]} | {cells[1]} |')
    lines.append('')
    lines.append('Retrieval and emotion accuracy are shown as percentages; other columns use their reported metric units. Missing metrics are explicit. CI is across seeds.')
    return '\n'.join(lines) + '\n'


def aggregate_seed_dirs(args):
    reports, names = [], []
    for item in args.multi_seed_dirs:
        directory = Path(item)
        candidates = [directory] if directory.is_file() else [directory / name for name in ('report.json', 'metrics.json', 'evaluation.json')]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path:
            report = json.loads(path.read_text())
        else:
            if not args.data:
                raise ValueError('--data is required when seed directories contain predictions instead of reports')
            seed_args = copy.copy(args)
            seed_args.prediction_dir = str(directory)
            seed_features = directory / 'evaluator_features.npz'
            if seed_features.exists():
                seed_args.alignment_features = str(seed_features)
            report = evaluate(seed_args, write_output=False)
        reports.append(report)
        names.append(directory.name)
    summary = aggregate_seed_reports(reports, names)
    output = Path(args.output)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    markdown = Path(args.markdown_output) if args.markdown_output else output.with_suffix('.md')
    markdown.write_text(table2_markdown(summary))
    print(json.dumps(dict(seeds=len(reports), output=str(output), markdown_output=str(markdown))))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data')
    parser.add_argument('--prediction-dir')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--output', required=True)
    parser.add_argument('--alignment-features')
    parser.add_argument('--gt-alignment-features')
    parser.add_argument('--evaluator-checkpoint', help='Optional frozen evaluator .pt checkpoint (auto-detected at evaluators/kids_seg_evaluators.pt when present)')
    parser.add_argument('--evaluator-text-features', help='Optional precomputed evaluator text features .npz (auto-detected alongside evaluator checkpoint)')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--jump-threshold', type=float, default=3.)
    parser.add_argument('--beat-sigma', type=float, default=.1)
    parser.add_argument('--retrieval-batch-size', type=int, default=32)
    parser.add_argument('--retrieval-repeats', type=int, default=20)
    parser.add_argument('--multi-seed-dirs', nargs='+')
    parser.add_argument('--markdown-output')
    args = parser.parse_args()
    if args.multi_seed_dirs:
        aggregate_seed_dirs(args)
    else:
        if not args.data or not args.prediction_dir:
            parser.error('--data and --prediction-dir are required for prediction evaluation')
        evaluate(args)


if __name__ == '__main__':
    main()
