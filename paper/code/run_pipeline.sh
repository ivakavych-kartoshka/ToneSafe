#!/usr/bin/env bash
# End-to-end ToneSafe EC2 pipeline: data -> train -> eval -> export
# Usage: bash code/run_pipeline.sh [data|train|eval|all]
set -euo pipefail

MODE="${1:-all}"
PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRATCH="/mnt/scratch"
[ -d "$SCRATCH" ] || SCRATCH="$PAPER_DIR/scratch"

export TMPDIR="$SCRATCH/tmp"
export HF_HOME="$SCRATCH/hf_cache"
export NO_TORCH_COMPILE=1
mkdir -p "$TMPDIR" "$HF_HOME" "$SCRATCH/data" "$SCRATCH/mfa_in" "$SCRATCH/mfa_out" "$SCRATCH/input" "$SCRATCH/asr_cache"

source ~/venv_tonesafe/bin/activate
cd "$PAPER_DIR"
mkdir -p runs/cells checkpoints logs

ensure_local_config() {
  if [ ! -f runs/local.json ]; then
    python - "$SCRATCH/asr_cache" << 'PY'
import json, pathlib, sys
cfg = json.loads(pathlib.Path("code/configs/local.example.json").read_text(encoding="utf-8"))
cfg["train_channels"].pop("voice_conversion", None)
cfg["asr_cache_dir"] = sys.argv[1]
cfg["max_steps"] = 10000
pathlib.Path("runs/local.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
PY
    echo "Created runs/local.json (voice_conversion removed until FreeVC adapter is added)."
  fi
}

run_data() {
  echo "=== [1/3] DOWNLOADING VIVOS & AISHELL-1 ==="
  python code/prepare_corpora.py download --out "$SCRATCH/data" --corpora vivos aishell1

  echo "=== [2/3] STAGING MFA CORPORA ==="
  if [ ! -f "$SCRATCH/mfa_in/staged_meta.json" ]; then
    python code/prepare_corpora.py stage-mfa \
      --raw "$SCRATCH/data" \
      --mfa-in "$SCRATCH/mfa_in" \
      --wav-out "$SCRATCH/input" \
      --corpora vivos aishell1
  else
    echo "Already staged: $SCRATCH/mfa_in/staged_meta.json"
  fi

  echo "=== [3/3] RUNNING MONTREAL FORCED ALIGNER (16 JOBS) ==="
  MFA_RUN="$HOME/miniforge3/bin/conda run -n mfa mfa"
  if [ "$(find "$SCRATCH/mfa_out/vi" -name '*.TextGrid' 2>/dev/null | wc -l)" -lt 10000 ]; then
    $MFA_RUN model download acoustic vietnamese_mfa
    $MFA_RUN model download dictionary vietnamese_mfa
    $MFA_RUN align --clean -j 16 --temporary_directory "$SCRATCH/mfa_tmp_vi" \
      "$SCRATCH/mfa_in/vi" vietnamese_mfa vietnamese_mfa "$SCRATCH/mfa_out/vi"
  else
    echo "Vietnamese MFA already complete ($(find "$SCRATCH/mfa_out/vi" -name '*.TextGrid' | wc -l) TextGrids)."
  fi
  if [ "$(find "$SCRATCH/mfa_out/zh" -name '*.TextGrid' 2>/dev/null | wc -l)" -lt 100000 ]; then
    $MFA_RUN model download acoustic mandarin_mfa
    $MFA_RUN model download dictionary mandarin_china_mfa
    $MFA_RUN align --clean -j 16 --temporary_directory "$SCRATCH/mfa_tmp_zh" \
      "$SCRATCH/mfa_in/zh" mandarin_china_mfa mandarin_mfa "$SCRATCH/mfa_out/zh"
  else
    echo "Mandarin MFA already complete ($(find "$SCRATCH/mfa_out/zh" -name '*.TextGrid' | wc -l) TextGrids)."
  fi

  python code/prepare_corpora.py build-manifest \
    --meta "$SCRATCH/mfa_in/staged_meta.json" \
    --textgrids "$SCRATCH/mfa_out" \
    --root "$SCRATCH/input" \
    --out "$SCRATCH/input"

  python code/protocol.py prepare \
    --clips "$SCRATCH/input/clips.csv" \
    --syllables "$SCRATCH/input/syllables.csv" \
    --root "$SCRATCH/input" \
    --out runs/manifest
  python code/protocol.py plan code/configs/rq1.json --out runs/rq1.csv
  python code/protocol.py plan code/configs/rq2.json --out runs/rq2.csv
  python code/protocol.py plan code/configs/rq3.json --out runs/rq3.csv
}

run_train() {
  ensure_local_config
  echo "=== [TRAIN 1/3] FOUR TONE CLASSIFIERS ==="
  for PAIR in "vi teacher" "vi scorer" "zh teacher" "zh scorer"; do
    read -r LANG SPLIT <<< "$PAIR"
    OUT="checkpoints/${LANG}-${SPLIT}.pt"
    if [ ! -f "$OUT" ]; then
      python code/train.py --data runs/manifest --out "$OUT" --device cuda --workers 4 \
        tone --language "$LANG" --split "$SPLIT" --epochs 12
    fi
  done

  echo "=== [TRAIN 2/3] 100-STEP PILOT BENCHMARK ==="
  if [ ! -f checkpoints/pilot-100.pt ]; then
    python code/train.py --data runs/manifest --out checkpoints/pilot-100.pt \
      --seed 17 --device cuda --batch 6 --workers 4 \
      watermark --settings runs/local.json --variant full --steps 100 --accumulate 4 \
      --aug-workers 8 --save-every 0 --log-every 25
    python - << 'PY'
import torch
s = torch.load("checkpoints/pilot-100.pt", map_location="cpu", weights_only=True)
w = s["wall_seconds"]
v = (s["peak_allocated_bytes"] or 0) / 1e9
print(f"[PILOT 100 steps] wall={w:.1f}s | est_25k_single={w*250/3600:.2f}h | peak_VRAM={v:.2f}GB")
PY
  fi

  echo "=== [TRAIN 3/3] 7 VARIANTS x 3 SEEDS = 21 RUNS (2 JOBS PARALLEL ON L4 23GB, ~16GB VRAM) ==="
  MAX_PARALLEL="${MAX_PARALLEL:-2}"
  VARIANTS=(full drop_f0 drop_tone drop_band drop_all_tone drop_residual drop_augmentation)
  JOB_COUNT=0
  for V in "${VARIANTS[@]}"; do
    for S in 17 31 47; do
      OUT="checkpoints/${V}-${S}.pt"
      if [ -f "$OUT" ]; then
        echo "  Already finished: $OUT"
        continue
      fi
      while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
        wait -n || true
      done
      echo ">>> Launching: variant=$V seed=$S"
      python code/train.py --data runs/manifest --out "$OUT" \
        --seed "$S" --device cuda --batch 6 --workers 2 \
        watermark --settings runs/local.json --variant "$V" \
        --steps 25000 --accumulate 4 --aug-workers 6 \
        --save-every 1000 --log-every 100 --resume \
        > "logs/train_${V}_${S}.log" 2>&1 &
      JOB_COUNT=$((JOB_COUNT + 1))
    done
  done
  wait
  echo ">>> Completed all queued training jobs ($JOB_COUNT launched)."
}

run_eval() {
  ensure_local_config
  echo "=== [EVAL 1/2] SCORING SUPPORTED RQ1 + RQ2 + RQ3 CELLS (5 WORKERS PARALLEL) ==="
  python - << 'PY'
import csv, pathlib, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

available_corpora = set()
with open("runs/manifest/clips.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["split"] == "test":
            available_corpora.add(r["corpus"])

jobs = []
seen = set()
for plan_file in ("runs/rq1.csv", "runs/rq2.csv", "runs/rq3.csv"):
    for r in csv.DictReader(open(plan_file, encoding="utf-8")):
        if r["corpus"] not in available_corpora:
            continue
        if r["method"] in {"Timbre", "SimpleMark"} or r["channel"] == "voice_conversion":
            continue
        # Adaptive pitch channels are only plotted/tested for ToneSafe full in protocol.py (Figure 4 & Appendix B)
        if r["channel"].startswith("adaptive_") and r["method"] != "ToneSafe":
            continue
        key = (r["corpus"], r["method"], r["variant"], r["channel"], r["severity"], r["seed"])
        if key in seen:
            continue
        seen.add(key)
        out = pathlib.Path("runs/cells") / f"{r['corpus']}_{r['method']}_{r['variant']}_{r['channel']}_{r['severity']}_{r['seed']}.csv"
        if out.exists():
            continue
        cmd = [
            "python", "code/score.py", "cell",
            "--data", "runs/manifest", "--settings", "runs/local.json",
            "--method", r["method"], "--corpus", r["corpus"],
            "--variant", r["variant"], "--channel", r["channel"],
            "--severity", r["severity"], "--seed", r["seed"],
            "--device", "cuda", "--out", str(out),
        ]
        if r["method"] == "ToneSafe":
            ckpt = pathlib.Path(f"checkpoints/{r['variant']}-{r['seed']}.pt")
            if not ckpt.is_file():
                print("SKIP missing ckpt:", ckpt, flush=True)
                continue
            cmd += ["--checkpoint", str(ckpt)]
        jobs.append((key, cmd))

# Score fast methods (No-op, AudioSeal, ToneSafe) before slower WavMark sliding-window cells; identity first to warm caches
jobs.sort(key=lambda item: (1 if item[0][1] == "WavMark" else 0, 0 if item[0][3] == "identity" else 1, item[0][0], item[0][1], item[0][2]))
print(f"Queued {len(jobs)} evaluation cells across 5 parallel workers...", flush=True)
def _run(item):
    key, cmd = item
    res = subprocess.run(cmd)
    return key, res.returncode

done = 0
with ThreadPoolExecutor(max_workers=5) as ex:
    futs = [ex.submit(_run, j) for j in jobs]
    for fut in as_completed(futs):
        key, rc = fut.result()
        done += 1
        if rc != 0:
            print(f"[{done}/{len(jobs)}] FAILED CELL: {key}", flush=True)
        elif done % 25 == 0 or done == len(jobs):
            print(f"[{done}/{len(jobs)}] Scored cells OK", flush=True)
PY

  echo "=== [EVAL 2/2] MERGE -> STATS -> EXPORT ==="
  mapfile -t CELL_FILES < <(find runs/cells -maxdepth 1 -name '*.csv' ! -name '*.diagnostics.csv' | sort)
  python code/score.py merge "${CELL_FILES[@]}" --out runs/observations.csv
  python code/stats.py runs/observations.csv --out runs/contrasts.csv
  python code/protocol.py export --observations runs/observations.csv
  echo "=== EXPORT COMPLETE: results/ updated ==="
}

case "$MODE" in
  data)  run_data ;;
  train) run_train ;;
  eval)  run_eval ;;
  all)   run_data; run_train; run_eval ;;
  *)     echo "Usage: $0 [data|train|eval|all]"; exit 1 ;;
esac
