"""Evaluate dance motion and summarize results across random seeds."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist
import torch

from .geometry import forward_kinematics
from .vendor.aist_features.kinetic import extract_kinetic_features
from .vendor.aist_features.manual import extract_manual_features


def dance_metrics(motion, fps=30):
    joints = forward_kinematics(torch.as_tensor(motion, dtype=torch.float32)).numpy()
    return {}, joints - joints[:1, :1]


def _mean_ci(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(mean=float(values.mean()),
                ci95=float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.,
                n=int(len(values)))


def evaluate(args, write_output=True):
    root = Path(args.data)
    predictions = Path(args.prediction_dir)
    manifest = json.loads((root / 'manifest.json').read_text())
    entries = [r for r in manifest['samples'] if r['split'] == args.split]
    if not entries:
        raise ValueError('No samples in requested evaluation split')
    per_sample, skipped, pred_k, gt_k, pred_g, gt_g = [], [], [], [], [], []
    for entry in entries:
        path = predictions / (entry['name'] + '.npz')
        if not path.exists():
            skipped.append(dict(name=entry['name'], reason='prediction_missing'))
            continue
        with np.load(root / entry['path'], allow_pickle=False) as file:
            truth, valid, mask = file['motion'], file['valid_mask'], file['motif_mask']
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
        pred_metrics, local_pred = dance_metrics(predicted, manifest['fps'])
        gt_metrics, local_gt = dance_metrics(truth, manifest['fps'])
        pred_k.append(extract_kinetic_features(local_pred))
        gt_k.append(extract_kinetic_features(local_gt))
        pred_g.append(extract_manual_features(local_pred))
        gt_g.append(extract_manual_features(local_gt))
        per_sample.append(dict(name=entry['name'], prediction=pred_metrics, ground_truth=gt_metrics,
                               motif_preserved_exactly=bool(np.array_equal(predicted[mask], motifs[mask])) if motifs is not None else None))
    report = dict(samples=len(per_sample), skipped=skipped, per_sample=per_sample,
                  prediction={}, ground_truth={},
                  dataset_contains_unreviewed=manifest.get('contains_unreviewed', False),
                  protocol=dict(fps=manifest['fps'], up_axis='y',
                                diversity='AIST++ kinetic/manual features; both distributions standardized using GT statistics',
                                uncertainty='Evaluator/protocol details are not fully specified in the manuscript; numeric table equivalence is not claimed'))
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
    if write_output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(samples=len(per_sample), skipped=len(skipped), output=args.output)))
    return report


TABLE2_METRICS = (
    ('Dist_k', 'Distk', '↑', 1.),
    ('Dist_g', 'Distg', '↑', 1.),
)


def _report_metric(report, group, key):
    value = report.get(group, {}).get(key)
    if value is None and key in ('Distk', 'Distg'):
        value = report.get(key, {}).get(group)
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def aggregate_seed_reports(reports, seed_names=None):
    if not reports:
        raise ValueError('At least one seed report is required')
    if seed_names is None:
        seed_names = [str(index) for index in range(len(reports))]
    result = dict(seeds=list(seed_names), seed_count=len(reports),
                  protocol='Across-seed mean and 1.96*sample_std(ddof=1)/sqrt(seed_count); one seed has ci95=0.',
                  prediction={}, ground_truth={})
    for group in ('prediction', 'ground_truth'):
        for label, key, direction, scale in TABLE2_METRICS:
            values = [_report_metric(report, group, key) for report in reports]
            valid = [value for value in values if value is not None]
            stats = _mean_ci(valid) if valid else dict(mean=None, ci95=None, n=0)
            missing = [name for name, value in zip(seed_names, values) if value is None]
            result[group][key] = dict(stats, table_label=label, direction=direction,
                                      display_scale=scale, missing_seeds=missing)
    return result


def table2_markdown(summary):
    lines = ['| Metric | Prediction (mean ± 95% CI) | Ground Truth (mean ± 95% CI) |',
             '|---|---:|---:|']
    for label, key, direction, scale in TABLE2_METRICS:
        if key not in summary['prediction']:
            continue
        cells = []
        for group in ('prediction', 'ground_truth'):
            metric = summary[group][key]
            cells.append('unavailable' if metric['mean'] is None else
                         f"{metric['mean'] * scale:.3f} ± {metric['ci95'] * scale:.3f}")
        lines.append(f'| {label} {direction} | {cells[0]} | {cells[1]} |')
    lines.append('')
    lines.append('Missing metrics are explicit. CI is across seeds.')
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
    parser.add_argument('--device', help=argparse.SUPPRESS)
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
