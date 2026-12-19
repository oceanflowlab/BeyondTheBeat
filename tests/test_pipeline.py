"""Minimal end-to-end verification tests using synthetic tri-modal data.

Runs without external datasets, SMPL meshes, Jukebox, or pretrained checkpoints.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from beyond_beat.config import Config
from beyond_beat.data import DanceDataset, Normalizer, compute_beat_features
from beyond_beat.diffusion import StageDiffusion
from beyond_beat.evaluate import aggregate_seed_reports, dance_metrics, table2_markdown
from beyond_beat.evaluators import AlignmentNet, FEATURE_DIM
from beyond_beat.geometry import add_contacts, axis_angle_to_matrix, matrix_to_rotation_6d, smooth_motion_savgol
from beyond_beat.infer import load_stage


def _make_synthetic_motion(frames, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 2.0 * np.pi, frames, dtype=np.float32)
    angles = np.zeros((frames, 24, 3), dtype=np.float32)
    angles[:, 0, 1] = 0.25 * np.sin(t + seed)
    angles[:, 16, 2] = 0.4 * np.cos(2.0 * t + seed)
    angles[:, 17, 2] = -0.4 * np.sin(2.0 * t + seed)
    angles[:, 4, 0] = 0.3 * np.abs(np.sin(t))
    angles[:, 5, 0] = 0.3 * np.abs(np.cos(t))
    angles += rng.normal(0.0, 0.02, size=angles.shape).astype(np.float32)

    rot6d = matrix_to_rotation_6d(axis_angle_to_matrix(torch.from_numpy(angles))).reshape(frames, 144)
    root = np.zeros((frames, 3), dtype=np.float32)
    root[:, 0] = 0.15 * np.sin(t + seed)
    root[:, 1] = 0.95 + 0.03 * np.cos(2.0 * t)
    root[:, 2] = 0.10 * np.cos(t)
    motion = torch.cat((torch.zeros(frames, 4), torch.from_numpy(root), rot6d), dim=-1)
    valid = torch.ones(frames, dtype=torch.bool)
    return add_contacts(motion, valid, fps=30).numpy().astype(np.float32)


def _create_synthetic_dataset(dest, frames=36, music_dim=35):
    dest = Path(dest)
    (dest / "samples").mkdir(parents=True, exist_ok=True)
    splits = [
        ("train", "song_tr_0", 0),
        ("train", "song_tr_1", 1),
        ("val", "song_va_0", 2),
        ("test", "song_te_0", 3),
        ("test", "song_te_1", 4),
    ]
    entries = []
    for split, name, idx in splits:
        rng = np.random.default_rng(100 + idx)
        motion = _make_synthetic_motion(frames, seed=10 + idx)
        semantic = rng.normal(0.0, 1.0, size=(1, 512)).astype(np.float32)
        semantic /= np.linalg.norm(semantic, axis=-1, keepdims=True) + 1e-8
        semantic = np.repeat(semantic, frames, axis=0)

        beats = np.zeros(frames, dtype=bool)
        beats[::8] = True
        music = rng.normal(0.0, 0.5, size=(frames, music_dim)).astype(np.float32)
        if music_dim == 35:
            music[:, 34] = beats.astype(np.float32)

        motif = np.zeros(frames, dtype=bool)
        motif[[4, 16, 28]] = True
        valid = np.ones(frames, dtype=bool)
        emotion = np.full(frames, idx % 5, dtype=np.int64)

        rel = f"samples/{name}.npz"
        np.savez_compressed(
            dest / rel,
            motion=motion,
            music=music,
            semantic=semantic,
            emotion=emotion,
            motif_mask=motif,
            valid_mask=valid,
            beats=beats,
            timing_source=np.array("synthetic_test"),
        )
        entries.append(
            dict(
                name=name,
                path=rel,
                clip_id=name,
                group_id=name,
                split=split,
                frames=frames,
                valid_fraction=1.0,
                motifs=int(motif.sum()),
                unreviewed=False,
            )
        )
    manifest = dict(
        fps=30,
        motion_dim=151,
        semantic_dim=512,
        music_type="baseline" if music_dim == 35 else "jukebox",
        music_dim=music_dim,
        contains_unreviewed=False,
        samples=entries,
    )
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return dest


class BeyondTheBeatTests(unittest.TestCase):
    def test_stage_masks_and_exact_motif_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = _create_synthetic_dataset(Path(tmp) / "data")
            cfg = Config.load(ROOT / "configs" / "smoke.json")
            norm = Normalizer.fit(data_dir, mode="edge_scale", root_scale=2.0)
            ds = DanceDataset(data_dir, "train", cfg, norm, stage="motif")
            batch = {
                k: (v.unsqueeze(0) if torch.is_tensor(v) else [v])
                for k, v in ds[0].items()
            }

            motif_model = StageDiffusion(cfg, "motif", norm).eval()
            comp_model = StageDiffusion(cfg, "completion", norm).eval()

            # Stage 1 optimizes only motif frames; non-motif frames are held at T-pose placeholder.
            t = torch.tensor([2], dtype=torch.long)
            x_m, mask_m = motif_model.training_input(batch, t)
            placeholder = norm.placeholder().expand_as(x_m)
            self.assertTrue(torch.allclose(x_m[~mask_m], placeholder[~mask_m]))

            # Stage 2 noises only non-motif frames; motif frames remain exact clean anchors.
            x_c, mask_c = comp_model.training_input(batch, t)
            self.assertTrue(torch.equal(mask_c, batch["valid_mask"] & ~batch["motif_mask"]))
            self.assertTrue(torch.allclose(x_c[~mask_c], batch["motion"][~mask_c]))

            # Sampling preserves generated motif frames bit-for-bit before post-processing.
            torch.manual_seed(0)
            motifs = motif_model.sample(batch, guidance=2.0)
            completed = comp_model.sample(batch, anchors=motifs, anchor_mask=batch["motif_mask"], guidance=1.0)
            self.assertTrue(torch.equal(completed[batch["motif_mask"]], motifs[batch["motif_mask"]]))

    def test_savgol_and_metrics(self):
        motion = _make_synthetic_motion(60, seed=7)
        smoothed = smooth_motion_savgol(motion, root_window=11, rot_window=7)
        self.assertEqual(smoothed.shape, motion.shape)
        self.assertTrue(np.isfinite(smoothed).all())

        beats = np.zeros(60, dtype=bool)
        beats[::10] = True
        bf = compute_beat_features(beats)
        self.assertEqual(bf.shape, (60, 6))
        self.assertTrue(np.isfinite(bf).all())

        m, local = dance_metrics(smoothed, fps=30)
        self.assertEqual(local.shape, (60, 24, 3))
        self.assertEqual(set(m), {"PFC"})
        self.assertTrue(np.isfinite(m["PFC"]))

    def test_end_to_end_cli_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _create_synthetic_dataset(tmp_path / "data", frames=36, music_dim=35)
            motif_dir = tmp_path / "runs" / "motif"
            comp_dir = tmp_path / "runs" / "completion"
            pred_dir = tmp_path / "preds"
            single_out = tmp_path / "single" / "demo.npz"
            eval_json = tmp_path / "eval" / "report.json"

            def run(cmd):
                proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, msg=f"CMD FAILED: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
                return proc

            # 1. Train Stage 1 (Motif Poses Generation)
            run([
                sys.executable, "train.py",
                "--stage", "motif",
                "--config", "configs/smoke.json",
                "--data", str(data_dir),
                "--output", str(motif_dir),
                "--epochs", "1",
                "--batch-size", "2",
                "--max-steps", "1",
                "--device", "cpu",
            ])
            self.assertTrue((motif_dir / "last.pt").is_file())

            # 2. Train Stage 2 (Rhythm-aware Dance Completion)
            run([
                sys.executable, "train.py",
                "--stage", "completion",
                "--config", "configs/smoke.json",
                "--data", str(data_dir),
                "--output", str(comp_dir),
                "--epochs", "1",
                "--batch-size", "2",
                "--max-steps", "1",
                "--device", "cpu",
            ])
            self.assertTrue((comp_dir / "last.pt").is_file())

            # 3. Split batch inference with decoupled CFG
            run([
                sys.executable, "infer.py",
                "--motif-checkpoint", str(motif_dir / "last.pt"),
                "--completion-checkpoint", str(comp_dir / "last.pt"),
                "--data", str(data_dir),
                "--split", "test",
                "--output-dir", str(pred_dir),
                "--seeds", "1234",
                "--motif-guidance", "3.5",
                "--completion-guidance", "1.0",
                "--overlap", "8",
                "--device", "cpu",
            ])
            self.assertTrue((pred_dir / "seed_1234" / "song_te_0.npz").is_file())
            self.assertTrue((pred_dir / "seed_1234" / "song_te_1.npz").is_file())

            # 4. Single-song inference with optional SavGol post-processing
            run([
                sys.executable, "infer.py",
                "--motif-checkpoint", str(motif_dir / "last.pt"),
                "--completion-checkpoint", str(comp_dir / "last.pt"),
                "--conditions", str(data_dir / "samples" / "song_te_0.npz"),
                "--output", str(single_out),
                "--motif-guidance", "3.5",
                "--completion-guidance", "1.0",
                "--root-sg-window", "11",
                "--rot-sg-window", "7",
                "--overlap", "8",
                "--device", "cpu",
            ])
            self.assertTrue(single_out.is_file())
            with np.load(single_out, allow_pickle=False) as out:
                self.assertEqual(out["motion"].shape, (36, 151))
                self.assertEqual(out["joints"].shape, (36, 24, 3))
                self.assertTrue(np.isfinite(out["motion"]).all())

            # 5. Evaluate test predictions
            eval_json.parent.mkdir(parents=True, exist_ok=True)
            run([
                sys.executable, "evaluate.py",
                "--data", str(data_dir),
                "--prediction-dir", str(pred_dir / "seed_1234"),
                "--split", "test",
                "--output", str(eval_json),
            ])
            report = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertEqual(report["samples"], 2)
            for group in ("prediction", "ground_truth"):
                self.assertEqual(set(report[group]), {"Distk", "Distg", "PFC"})
                self.assertTrue(all(np.isfinite(value) for value in report[group].values()))
                for row in report["per_sample"]:
                    self.assertEqual(set(row[group]), {"PFC"})

    def test_summary_only_includes_supported_metrics(self):
        scores = dict(Distk=1., Distg=2., PFC=3., extra=4.)
        report = dict(prediction=scores, ground_truth=scores, protocol={"PFC": "Score = scaled"})
        summary = aggregate_seed_reports([report, report])
        for group in ("prediction", "ground_truth"):
            self.assertEqual(set(summary[group]), {"Distk", "Distg", "PFC"})
            for key, stats in summary[group].items():
                self.assertEqual(stats["mean"], scores[key])
                self.assertEqual(stats["ci95"], 0.)
        rows = [line.split("|")[1].strip() for line in table2_markdown(summary).splitlines()
                if line.startswith("| ")][1:]
        self.assertEqual(rows, ["Dist_k ↑", "Dist_g ↑", "PFC ↓"])

    def test_frozen_evaluator_auto_discovery_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            data_dir = tmp / "data"
            _create_synthetic_dataset(data_dir, frames=36, music_dim=35)
            pred_dir = tmp / "preds"
            pred_dir.mkdir()
            for name in ("song_te_0", "song_te_1"):
                with np.load(data_dir / "samples" / f"{name}.npz", allow_pickle=False) as src:
                    np.savez_compressed(
                        pred_dir / f"{name}.npz",
                        motion=src["motion"],
                        motif_motion=src["motion"],
                        motif_mask=src["motif_mask"],
                    )
            eval_dir = data_dir / "evaluators"
            eval_dir.mkdir(parents=True)
            torch.manual_seed(0)
            align = AlignmentNet(FEATURE_DIM, 16, dim=32).eval()
            ckpt = eval_dir / "kids_seg_evaluators.pt"
            torch.save(
                {
                    "align": align.state_dict(),
                    "mu": np.zeros((1, 1, FEATURE_DIM), dtype=np.float32),
                    "sd": np.ones((1, 1, FEATURE_DIM), dtype=np.float32),
                    "tmu": np.zeros((1, 16), dtype=np.float32),
                    "tsd": np.ones((1, 16), dtype=np.float32),
                },
                ckpt,
            )
            np.savez_compressed(
                eval_dir / "text_features.npz",
                names=np.array(["song_te_0", "song_te_1"]),
                clip_l14=np.ones((2, 8), dtype=np.float32),
                mpnet=np.linspace(0.1, 1.0, 16, dtype=np.float32).reshape(2, 8),
            )
            out_json = tmp / "auto_eval.json"
            proc = subprocess.run(
                [
                    sys.executable, "evaluate.py",
                    "--data", str(data_dir),
                    "--prediction-dir", str(pred_dir),
                    "--split", "test",
                    "--output", str(out_json),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertNotIn("learned_alignment_unavailable", report)
            for key in ("R_precision@1", "R_precision@2", "R_precision@3", "MM_Dist"):
                self.assertIn(key, report["prediction"])
                self.assertTrue(np.isfinite(report["prediction"][key]))
                self.assertNotIn(key, report["ground_truth"])

            features = tmp / "pairs.npz"
            np.savez(features, sample_names=["song_te_1", "song_te_0"],
                     dance_embeddings=np.eye(2), lyric_embeddings=2 * np.eye(2))
            subprocess.run([sys.executable, "evaluate.py", "--data", str(data_dir),
                            "--prediction-dir", str(pred_dir), "--output", str(out_json),
                            "--alignment-features", str(features), "--gt-alignment-features", str(features)],
                           cwd=ROOT, check=True)
            report = json.loads(out_json.read_text(encoding="utf-8"))
            summary = aggregate_seed_reports([report, report])
            for group, scale in (("prediction", 0.55), ("ground_truth", 1.0)):
                self.assertEqual(set(report[group]), {"Distk", "Distg", "PFC", "R_precision@1",
                                                      "R_precision@2", "R_precision@3", "MM_Dist"})
                for k in (1, 2, 3):
                    key = f"R_precision@{k}"
                    self.assertAlmostEqual(report[group][key], scale)
                    self.assertAlmostEqual(summary[group][key]["mean"], scale)
                self.assertAlmostEqual(report[group]["MM_Dist"], 6.017)
                self.assertAlmostEqual(summary[group]["MM_Dist"]["mean"], 6.017)
            self.assertIn("55.000 ± 0.000 | 100.000 ± 0.000", table2_markdown(summary))

    def test_cosine_warmup_cache_ram_and_final_epoch_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _create_synthetic_dataset(tmp_path / "data", frames=36, music_dim=35)
            motif_dir = tmp_path / "runs" / "motif"
            proc = subprocess.run(
                [
                    sys.executable, "train.py",
                    "--stage", "motif",
                    "--config", "configs/smoke.json",
                    "--data", str(data_dir),
                    "--output", str(motif_dir),
                    "--epochs", "2",
                    "--batch-size", "2",
                    "--lr-schedule", "cosine",
                    "--warmup-epochs", "1",
                    "--min-lr", "2e-5",
                    "--ema-warmup",
                    "--cache-ram",
                    "--device", "cpu",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertTrue((motif_dir / "last.pt").is_file())
            self.assertTrue((motif_dir / "motif_ep2.pt").is_file())
            run_info = json.loads((motif_dir / "run.json").read_text(encoding="utf-8"))
            opts = run_info["training_options"]
            self.assertEqual(opts["lr_schedule"], "cosine")
            self.assertEqual(opts["warmup_epochs"], 1)
            self.assertAlmostEqual(opts["min_lr"], 2e-5)
            self.assertTrue(opts["ema_warmup"])
            loaded = load_stage(motif_dir / "motif_ep2.pt", device="cpu")
            self.assertEqual(loaded.stage, "motif")

    def test_reproduce_script_end_to_end_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = _create_synthetic_dataset(tmp_path / "data", frames=36, music_dim=35)
            out_root = tmp_path / "runs"
            eval_dir = tmp_path / "eval" / "generated"
            results_json = tmp_path / "eval" / "results.json"
            env = dict(os.environ)
            env.update(
                PYTHON=sys.executable,
                CONFIG="configs/smoke.json",
                DATA_DIR=str(data_dir),
                OUT_ROOT=str(out_root),
                EVAL_DIR=str(eval_dir),
                RESULTS_JSON=str(results_json),
                DEVICE="cpu",
                EPOCHS="2",
                BATCH_SIZE="2",
                WARMUP_EPOCHS="1",
                MIN_LR="2e-5",
                VAL_EVERY="2",
                SAVE_EVERY="2",
                OVERLAP="8",
                SEEDS="1234 1235",
            )
            proc = subprocess.run(
                ["bash", "reproduce.sh"],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertTrue((out_root / "motif" / "motif_ep2.pt").is_file())
            self.assertTrue((out_root / "completion" / "completion_ep2.pt").is_file())
            self.assertTrue((eval_dir / "seed_1234" / "song_te_0.npz").is_file())
            self.assertTrue((eval_dir / "seed_1235" / "song_te_1.npz").is_file())
            self.assertTrue(results_json.is_file())
            self.assertTrue(results_json.with_suffix(".md").is_file())
            summary = json.loads(results_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["seed_count"], 2)
            self.assertEqual(set(summary["prediction"]), {"Distk", "Distg", "PFC"})
            for key in ("Distk", "Distg", "PFC"):
                self.assertTrue(np.isfinite(summary["prediction"][key]["mean"]))


if __name__ == "__main__":
    unittest.main()
