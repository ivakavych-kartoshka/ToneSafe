"""Generate 200 held-out AI-generated (VITS TTS) test utterances (100 ViTTS + 100 ZhTTS)
at native 16 kHz from official VIVOS & AISHELL-1 test transcripts using open-source VITS checkpoints:
  - Vietnamese: facebook/mms-tts-vie
  - Mandarin:   BricksDisplay/vits-cmn (pinyin TONE3 input via pypinyin)
"""
from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pypinyin import Style, pinyin
from transformers import AutoTokenizer, VitsModel

RATE = 16000
ROOT = Path(r"d:\NCKH\ACL\A07_ToneSafe")
CLIPS_CSV = ROOT / "ec2_backup" / "A07_ToneSafe" / "paper" / "runs" / "manifest" / "clips.csv"
OUT_DIR = ROOT / "paper" / "runs" / "tts_panel"
WAV_DIR = OUT_DIR / "wav"


def zh_to_vits_pinyin(text: str) -> str:
    chars = [c for c in text if "\u4e00" <= c <= "\u9fff"]
    pys = pinyin("".join(chars), style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
    return " ".join(p[0] for p in pys if p and p[0])


def main():
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = random.Random(2026)

    by_corpus = {"VIVOS": [], "AISHELL-1": []}
    with CLIPS_CSV.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["split"] == "test" and r["corpus"] in by_corpus:
                min_chars = 45 if r["corpus"] == "VIVOS" else 18
                if len(r["transcript"].strip()) >= min_chars:
                    by_corpus[r["corpus"]].append(r)

    manifest = []
    specs = [
        ("VIVOS", "vi", "ViTTS", "facebook/mms-tts-vie", 100),
        ("AISHELL-1", "zh", "ZhTTS", "BricksDisplay/vits-cmn", 100),
    ]

    for corpus, lang, out_corpus, repo, target_n in specs:
        t0 = time.time()
        print(f"Loading {repo} on {device}...", flush=True)
        tok = AutoTokenizer.from_pretrained(repo, token=False)
        model = VitsModel.from_pretrained(repo, token=False).to(device).eval()
        assert model.config.sampling_rate == RATE, f"Unexpected sr {model.config.sampling_rate}"

        pool = list(by_corpus[corpus])
        rng.shuffle(pool)
        valid = []
        tried = 0
        for src in pool:
            if len(valid) >= target_n:
                break
            tried += 1
            raw_txt = src["transcript"].strip()
            # Concatenate two held-out test sentences if single sentence is short, or filter >= 4.0s
            tts_in = raw_txt.lower() if lang == "vi" else zh_to_vits_pinyin(raw_txt)
            if not tts_in:
                continue
            inp = tok(tts_in, return_tensors="pt").to(device)
            if inp["input_ids"].shape[-1] == 0:
                continue
            torch.manual_seed(2026 + tried)
            with torch.inference_mode():
                wav = model(**inp).waveform[0].float().cpu().numpy()
            if len(wav) < int(4.0 * RATE):
                continue
            # Normalize peak to ~0.90 to prevent clipping while preserving natural dynamics
            peak = float(np.max(np.abs(wav)))
            if peak > 1e-6:
                wav = wav * min(1.0, 0.90 / peak)
            wav = np.clip(wav, -1.0, 1.0).astype(np.float32)

            cid = f"tts_{lang}_{len(valid) + 1:04d}_{src['clip_id']}"
            out_wav = WAV_DIR / f"{cid}.wav"
            sf.write(out_wav, wav, RATE, subtype="PCM_16")
            valid.append({
                "clip_id": cid,
                "source_clip_id": src["clip_id"],
                "corpus": out_corpus,
                "language": lang,
                "model": repo,
                "speaker_id": repo,
                "transcript": raw_txt,
                "tts_input": tts_in,
                "duration_s": round(len(wav) / RATE, 2),
                "wav": str(out_wav),
            })
        print(f"[{out_corpus}] Generated {len(valid)}/{target_n} >=4s clips (tried {tried}) in {time.time()-t0:.1f}s", flush=True)
        manifest.extend(valid)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    out_json = OUT_DIR / "tts_manifest.json"
    out_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE: {len(manifest)} total VITS AI-speech clips -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
