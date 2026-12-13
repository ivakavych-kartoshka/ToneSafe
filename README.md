# ToneSafe

**Tone-Preserving Speech Watermarking for Vietnamese and Mandarin** (ACL 2027 / ARR long-paper workspace & experiment pipeline).

Speech watermarks can maintain high utterance-level quality scores (PESQ, STOI, MOS) while subtly perturbing the pitch ($F_0$) contour enough to flip lexical tone (e.g., Vietnamese *má* vs. *mà*). **ToneSafe** extends AudioSeal-style waveform watermarking with three tone-preservation objectives:

1. **$F_0$ contour consistency (`f0`)** over voiced syllable nuclei using CREPE.
2. **Tone-classifier posterior consistency (`tone`)** via KL divergence against a frozen per-language teacher classifier.
3. **Voiced-nucleus residual band restriction (`band`)** penalizing watermark energy around the fundamental frequency band.

The evaluation framework defines a **paired Tone Error Rate (TER)** on MFA-aligned syllable boundaries across Vietnamese (**VIVOS**) and Mandarin (**AISHELL-1**), alongside intelligibility (CER via PhoWhisper / Whisper), acoustic quality (PESQ, STOI), payload recovery (16-bit BA, calibrated TPR at ≤ 1% FPR), standard channel robustness (MP3, Opus, resampling, pitch shift, voice conversion), and adaptive nucleus-targeted pitch attacks.

---

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── A07_ToneSafe_plan.pdf
└── paper/
    ├── main.tex                  # LaTeX manuscript entry point
    ├── sections/                 # Manuscript sections (abstract, method, evaluation, ...)
    ├── appendix/                 # Implementation details & attack protocol
    ├── figures/                  # Editable TikZ / PGFPlots figures
    ├── tables/                   # LaTeX table templates
    ├── results/                  # Auto-exported CSV/TeX table rows & provenance.json
    ├── audit/                    # Claim, citation, figure, and venue audit reports
    └── code/
        ├── prepare_corpora.py    # VIVOS & AISHELL-1 download, MFA staging, manifest builder
        ├── protocol.py           # Manifest validation, RQ1/RQ2/RQ3 plan generation, LaTeX export
        ├── train.py              # Tone classifiers & ToneSafe watermark training (bf16, resume)
        ├── score.py              # Cell evaluation (TER, CER, PESQ, STOI, BA, TPR/FPR) & merge
        ├── stats.py              # Paired speaker permutation tests, bootstrap CIs, Holm correction
        ├── audio.py              # Audio I/O, codec/resampling/pitch channels, watermark adapters
        ├── nucleus_stress.py     # Adaptive nucleus-targeted vs. adjacent-band pitch attacks
        ├── run_pipeline.sh       # End-to-end runner (data -> train -> eval -> export)
        ├── requirements.txt      # Python dependencies
        └── configs/              # local.example.json, rq1.json, rq2.json, rq3.json
```

---

## Environment Setup (Linux + NVIDIA GPU)

### 1. System dependencies
```bash
sudo apt-get update
sudo apt-get install -y build-essential ffmpeg libsndfile1 sox python3-venv python3-dev
```
Verify FFmpeg includes both MP3 and Opus encoders:
```bash
ffmpeg -encoders 2>/dev/null | grep -E "libmp3lame|libopus"
```

### 2. Python environment (`tonesafe`)
```bash
python3 -m venv ~/venv_tonesafe
source ~/venv_tonesafe/bin/activate
pip install --upgrade pip wheel setuptools cython
pip install -r paper/code/requirements.txt pypinyin
```

### 3. Montreal Forced Aligner (`mfa`, separate Conda/Mamba env)
```bash
mamba create -y -n mfa -c conda-forge montreal-forced-aligner spacy spacy-pkuseg pip
~/miniforge3/envs/mfa/bin/pip install dragonmapper hanziconv
```

---

## Running the Pipeline

All commands run from `paper/`:

### Option A — Automated End-to-End Runner
```bash
cd paper
bash code/run_pipeline.sh data   # Download VIVOS & AISHELL-1, run MFA (vi & zh), build manifests
bash code/run_pipeline.sh train  # Fit 4 tone models, run 100-step pilot, train 7 variants x 3 seeds
bash code/run_pipeline.sh eval   # Score supported RQ1/RQ2/RQ3 cells, merge, stats, export LaTeX
# Or run all stages sequentially:
bash code/run_pipeline.sh all
```

### Option B — Step-by-Step Commands
```bash
cd paper

# 1. Validate manifests & generate experiment matrices
python code/protocol.py prepare --clips input/clips.csv --syllables input/syllables.csv --root input --out runs/manifest
python code/protocol.py plan code/configs/rq1.json --out runs/rq1.csv
python code/protocol.py plan code/configs/rq2.json --out runs/rq2.csv
python code/protocol.py plan code/configs/rq3.json --out runs/rq3.csv

# 2. Train independent teacher & scorer tone classifiers (vi & zh)
python code/train.py --data runs/manifest --out checkpoints/vi-teacher.pt --device cuda tone --language vi --split teacher
python code/train.py --data runs/manifest --out checkpoints/vi-scorer.pt  --device cuda tone --language vi --split scorer
python code/train.py --data runs/manifest --out checkpoints/zh-teacher.pt --device cuda tone --language zh --split teacher
python code/train.py --data runs/manifest --out checkpoints/zh-scorer.pt  --device cuda tone --language zh --split scorer

# 3. Train ToneSafe (bf16 enabled automatically on supported CUDA GPUs, periodic checkpoint & resume)
python code/train.py --data runs/manifest --out checkpoints/full-17.pt --seed 17 --device cuda \
  watermark --settings runs/local.json --variant full --steps 10000 --accumulate 4 --save-every 1000 --resume

# 4. Evaluate a cell, merge observations, run paired speaker statistics, and export manuscript tables
python code/score.py cell --data runs/manifest --settings runs/local.json \
  --method ToneSafe --checkpoint checkpoints/full-17.pt --corpus VIVOS --seed 17 --device cuda --out runs/cells/full-vi-17.csv
python code/score.py merge runs/cells/full-vi-17.csv --out runs/observations.csv
python code/stats.py runs/observations.csv --out runs/contrasts.csv
python code/protocol.py export --observations runs/observations.csv
```

### Compiling the Manuscript
```bash
cd paper
latexmk -pdf main.tex
```

---

## Hardware & Compute Reference

Benchmarked on **AWS EC2 `g6.4xlarge`** (1× NVIDIA L4 24 GB VRAM, 16 vCPU, 64 GB RAM, 500 GB EBS + NVMe scratch):
- **Effective batch size 24** (`--batch 6 --accumulate 4`, 4s crops at 16 kHz, `bf16` + TF32 + GPU `pitch_shift`):
  - **Peak VRAM:** ~7.7 GB per run (runs 2 seeds concurrently on a single 24 GB L4 GPU).
  - **Throughput:** ~2.0 s/step single job (~0.62 steps/s combined across 2 concurrent jobs).
  - **Checkpointing:** Atomic `.ckpt.pt` saved every 1,000 steps for seamless `--resume`.

---

## Data, Adapters & Hygiene Notes

- **Corpora:** VIVOS (CC BY-NC-SA 4.0, Zenodo) and AISHELL-1 (Apache 2.0, OpenSLR 33) are downloaded automatically by `prepare_corpora.py`. Additional corpora (VietMed, ViTTS) and external adapters (`Timbre`, `SimpleMark`, FreeVC `voice_conversion`) require study-side licensing and adapter registration (see [paper/code/README.md](paper/code/README.md)).
- **Security:** SSH keys (`*.pem`), backups, raw datasets, checkpoints, and third-party reference PDFs are excluded via `.gitignore` and must never be committed.
