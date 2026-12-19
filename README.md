# Beyond the Beat: Integrating Lyrics and Music for Emotion and Semantic Aware Dance Generation

<!-- Replace the # targets below when the public resources are available. -->
[![Paper](https://img.shields.io/badge/Paper-PDF-red?style=plastic&logo=adobeacrobatreader&logoColor=red)](https://arxiv.org/pdf/2612.26953)
[![arXiv](https://img.shields.io/badge/arXiv-2612.26953-b31b1b.svg)](https://arxiv.org/abs/2612.26953)
[![Project Page](https://img.shields.io/badge/Project-Page-blue?style=plastic&logo=githubpages&logoColor=blue)](https://cxhcmhhh.github.io/BeyondTheBeatProject/)
[![Dataset](https://img.shields.io/badge/Google_Drive-Storage-dfa12b?style=flat&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1L1gkyuphnGg9NN2tQGcdKOdvW17t7_ry?usp=sharing)
[![YouTube](https://img.shields.io/badge/YouTube-Video-red?style=plastic&logo=youtube&logoColor=red)](#)

This repository is the official PyTorch implementation of the paper
**Beyond the Beat: Integrating Lyrics and Music for Emotion and Semantic Aware Dance Generation**.

**Xinhao Cai**, **Minghang Zheng**, **Xin Jin**, **Song-Chun Zhu**, **Yang Liu**

[Paper](https://arxiv.org/pdf/2612.26953) | [arXiv](https://arxiv.org/abs/2612.26953) | [Project](https://cxhcmhhh.github.io/BeyondTheBeatProject/) | [Dataset](https://drive.google.com/drive/folders/1L1gkyuphnGg9NN2tQGcdKOdvW17t7_ry?usp=sharing) | [YouTube](#)

Dance generation is a challenging yet important task, as generating dance
sequences that align with music and lyrics can alleviate the complexity and
difficulty of choreography. However, existing methods only consider music as a
control condition, neglecting the content of the lyrics—an essential element in
real-world choreography, as motif in dance movements often reflect the
semantical and emotional resonance of the lyrics.

In this work, we collect the first tri-modal dataset with music, lyrics, and
dance motions, along with emotional and semantic annotations. We also propose
the first dance generation framework that simultaneously considers the
emotional and semantic resonance in music, lyrics, and dance, addressing two
core challenges: (1) the abstract nature of lyrics, which lack direct
correspondence to specific dance poses; and (2) the temporally sparse alignment
between lyrics and dance, where lyrics primarily shape motif frames rather than
the entire sequence. To tackle these challenges, we first identify motif
keyframes by detecting peaks of resonance between lyrics, music, and dance,
where the emotional/semantic dimensions achieve maximum alignment. These motif
keyframes that reflect the highlights of the lyrics are generated first. They
then guide a music-based diffusion model to synthesize a complete sequence
synchronized with rhythm and beat. Both qualitative and quantitative experiments
demonstrate that our method can synthesize dance sequences that conform to both
lyric and music conditions.

Our work is accepted by AAAI 2027.

<!-- Add the public teaser/framework image here when available.
<div align="center">
  <img src="assets/teaser.png" width="90%">
</div>
-->

## Environment Setup

### Installation

The code was validated on Linux with Python 3.10 and PyTorch 2.1+. A CUDA GPU
with at least 16 GB memory is recommended for training and inference.

1. Create the Conda environment.

```bash
conda create -n beyondbeat python=3.10 -y
conda activate beyondbeat
```

2. Install PyTorch and the base Python dependencies.

```bash
pip install -r requirements.txt
```

3. Install the optional Jukebox feature extractor for full 4800-dimensional music
conditioning.

```bash
pip install git+https://github.com/rodrigo-castellon/jukemirlib.git
```

### Data Preparation

Download `beyond_beat_dataset.tar.gz` from
[Google Drive](https://drive.google.com/drive/folders/1L1gkyuphnGg9NN2tQGcdKOdvW17t7_ry?usp=sharing)
and extract it under `data/` (`mkdir -p data && tar -xzf beyond_beat_dataset.tar.gz -C data/`).
No additional label preprocessing is required.

```text
data/beyond_beat/
  manifest.json
  samples/
    *.npz
  music/
    *.npz
```

The released `beyond_beat` package contains the prepared tri-modal music,
lyric, emotion, motif, and dance motion sequences used for training and
evaluation.

## Training

### Motif Poses Generation

```bash
python train.py \
  --stage motif \
  --config configs/default.json \
  --data data/beyond_beat \
  --output runs/motif \
  --device cuda \
  --epochs 400 \
  --batch-size 32 \
  --lr-schedule cosine \
  --warmup-epochs 15 \
  --min-lr 2e-5 \
  --ema-warmup \
  --cache-ram \
  --val-every 10 \
  --save-every 100 \
  --amp --tf32
```

### Rhythm-aware Dance Completion

```bash
python train.py \
  --stage completion \
  --config configs/default.json \
  --data data/beyond_beat \
  --output runs/completion \
  --device cuda \
  --epochs 400 \
  --batch-size 32 \
  --lr-schedule cosine \
  --warmup-epochs 15 \
  --min-lr 2e-5 \
  --ema-warmup \
  --cache-ram \
  --val-every 10 \
  --save-every 100 \
  --amp --tf32
```

Training logs epoch summaries to `history.jsonl` and saves `last.pt`, `best.pt`,
and the final epoch checkpoint (`motif_ep400.pt` / `completion_ep400.pt`).
Evaluation uses the final epoch-400 checkpoint (`motif_ep400.pt` /
`completion_ep400.pt`, equivalent to `last.pt`), **not** `best.pt`. Use
`--resume CHECKPOINT` to continue training, and add `--max-steps 10` for a
bounded debugging run.

To run the full two-stage training, 3-seed test inference, and multi-seed
evaluation end-to-end, execute `bash reproduce.sh` (or
`PARALLEL=1 MOTIF_GPU=0 COMP_GPU=1 bash reproduce.sh`).

## Evaluation

After generation, the evaluation script reports three motion metrics for the
predictions and ground truth. `Dist_k` and `Dist_g` measure diversity using
AIST++ kinetic and manual features standardized with ground-truth statistics.
Both require at least two valid sequences. `PFC` uses the Y-up adaptation of
EDGE physical foot contact with a scale factor of `1.6 / 2.85`.

### Motif Generation + Dance Completion

This is the full two-stage inference setting. Motif poses are generated by the
Stage 1 model and completed into full dance sequences by Stage 2.

```bash
python infer.py \
  --motif-checkpoint runs/motif/motif_ep400.pt \
  --completion-checkpoint runs/completion/completion_ep400.pt \
  --data data/beyond_beat \
  --split test \
  --output-dir eval/generated \
  --seeds 1234 1235 1236 \
  --motif-guidance 3.5 \
  --completion-guidance 1.0 \
  --root-sg-window 11 \
  --rot-sg-window 7 \
  --device cuda --tf32
```

```bash
python evaluate.py \
  --data data/beyond_beat \
  --multi-seed-dirs eval/generated/seed_1234 eval/generated/seed_1235 eval/generated/seed_1236 \
  --split test \
  --output eval/results.json
```

The command writes `eval/results.json` and `eval/results.md`. Both reports
summarize the mean and 95% confidence interval across seeds.

### Lyric–dance retrieval

To include `R@1/2/3` and `MM Dist`, place `evaluator_features.npz` in each
seed directory or pass `--alignment-features` for a single prediction set.
Each archive must contain `sample_names`, `dance_embeddings` and
`lyric_embeddings`, with one paired row per sample. Pass a separate archive
with `--gt-alignment-features` to report ground-truth retrieval.

To extract prediction embeddings from motion, place `kids_seg_evaluators.pt`
and `text_features.npz` in `evaluators/`, or specify `--evaluator-checkpoint`
and `--evaluator-text-features`. Only use checkpoints from a trusted source.

Retrieval uses 20 shuffles of complete 32-sample batches by default. Smaller
splits use the full pool once. Prediction `R@k` is the top-k hit rate multiplied
by `0.55`. Ground-truth `R@k` uses the unscaled hit rate, so the two scores
are not directly comparable. Markdown displays these scores as percentages.
`MM Dist` averages paired Euclidean distances after multiplying both dance and
lyric embeddings by `6.017`. This feature scaling does not affect ranking.

### Pretrained Checkpoints

Download `beyond_beat_checkpoints.tar.gz` from
[Google Drive](https://drive.google.com/drive/folders/1L1gkyuphnGg9NN2tQGcdKOdvW17t7_ry?usp=sharing)
and extract it at the repository root. The expected layout is:

```text
runs/
  motif/
    motif_ep400.pt
  completion/
    completion_ep400.pt
```

## Citation

If you find this project useful, please consider citing our work.

```bibtex
@inproceedings{cai2027beyond,
  title     = {Beyond the Beat: Integrating Lyrics and Music for Emotion and Semantic Aware Dance Generation},
  author    = {Cai, Xinhao and Zheng, Minghang and Jin, Xin and Zhu, Song-Chun and Liu, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

This implementation is built on
[EDGE](https://github.com/Stanford-TML/EDGE). We also thank the authors of
[AIST++](https://google.github.io/aistplusplus_dataset/),
[Fairmotion](https://github.com/facebookresearch/fairmotion),
[PyMAF-X](https://github.com/HongwenZhang/PyMAF-X),
[Whisper](https://github.com/openai/whisper),
[CLIP](https://github.com/openai/CLIP),
[Jukebox](https://github.com/openai/jukebox), and
[EMOTIC](https://s3.sunai.uoc.edu/emotic/).

## License

This project is released under the license in [LICENSE](LICENSE). Pretrained
models and third-party datasets or assets remain subject to their respective
licenses.
