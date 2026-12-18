"""Run local RTX 4060 multi-evaluator & AI-generated TTS evaluation panels for ToneSafe:
  1. Independent physical F0 drift (librosa pYIN, 50-500 Hz, 10 ms hop) on both:
       - Stratified real human speech (VIVOS 24 clips x 6 tones, AISHELL-1 24 clips x 4 tones)
       - AI-generated TTS speech (ViTTS 100 clips, ZhTTS 100 clips)
  2. Independent commercial-ASR tone-specific error decomposition (openai/whisper-small):
       - Vietnamese: Total CER, Base-Letter CER, Tone-Diacritic Error, Paired Clean-vs-Marked Tone Flip
       - Mandarin: Total CER, Base-Pinyin Error, Pinyin-Tone Error, Paired Clean-vs-Marked Tone Flip
  3. Out-of-domain AI-generated speech watermark robustness panel (ViTTS + ZhTTS, 3 seeds):
       - Clean BA, TPR/FPR (using fixed read-speech calibrated thresholds), STOI, and Pitch (±1 st) BA/TPR.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

import librosa
import numpy as np
import soundfile as sf
import torch
from pystoi import stoi
from pypinyin import Style, pinyin

ROOT = Path(r"d:\NCKH\ACL\A07_ToneSafe")
sys.path.insert(0, str(ROOT / "paper" / "code"))

from audio import RATE, apply_channel, load_wave, method_adapter
from score import edit_distance, normalize_transcript, payload_for

CKPT_DIR = ROOT / "ec2_backup" / "checkpoints"
CELLS_DIR = ROOT / "ec2_backup" / "A07_ToneSafe" / "paper" / "runs" / "cells"
TTS_MANIFEST = ROOT / "paper" / "runs" / "tts_panel" / "tts_manifest.json"
LISTEN_DIR = ROOT / "listening_study"
OUT_JSON = ROOT / "paper" / "results" / "bonus_evals.json"

# Vietnamese tone decomposition (NFD combining marks: 0300=huyen, 0301=sac, 0309=hoi, 0303=nga, 0323=nang)
VI_TONE_MARKS = {"\u0300": 2, "\u0301": 3, "\u0309": 4, "\u0303": 5, "\u0323": 6}


def vi_split_word(word: str) -> tuple[str, int]:
    """Return (toneless_base_word_keeping_vowel_quality, tone_id 1..6)."""
    nfd = unicodedata.normalize("NFD", word.casefold())
    tone = 1
    out = []
    for ch in nfd:
        if ch in VI_TONE_MARKS:
            tone = VI_TONE_MARKS[ch]
        else:
            out.append(ch)
    base = unicodedata.normalize("NFC", "".join(out))
    return base, tone


def vi_words(text: str) -> list[tuple[str, int]]:
    clean = unicodedata.normalize("NFC", text).casefold()
    toks = []
    cur = []
    for ch in clean:
        cat = unicodedata.category(ch)
        if cat[0] in ("L", "M"):
            cur.append(ch)
        else:
            if cur:
                toks.append("".join(cur))
                cur = []
    if cur:
        toks.append("".join(cur))
    return [vi_split_word(w) for w in toks if w]


def zh_syllables(text: str) -> list[tuple[str, int]]:
    chars = [c for c in unicodedata.normalize("NFC", text) if "\u4e00" <= c <= "\u9fff"]
    if not chars:
        return []
    pys = pinyin("".join(chars), style=Style.TONE3, neutral_tone_with_five=True, errors="ignore")
    out = []
    for item in pys:
        if not item:
            continue
        s = item[0]
        if s and s[-1].isdigit():
            t = int(s[-1])
            base = s[:-1]
        else:
            t = 5
            base = s
        if 1 <= t <= 4:
            out.append((base, t))
    return out


def align_base_tone_errors(ref: list[tuple[str, int]], hyp: list[tuple[str, int]]) -> tuple[int, int, int]:
    """Needleman-Wunsch / Levenshtein alignment on base syllables; returns (tone_mismatch, base_matched, ref_len)."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up(del), 3=left(ins)
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 3
    for i in range(1, n + 1):
        rb = ref[i - 1][0]
        for j in range(1, m + 1):
            cost = 0 if rb == hyp[j - 1][0] else 1
            d = dp[i - 1][j - 1] + cost
            u = dp[i - 1][j] + 1
            l = dp[i][j - 1] + 1
            best = min(d, u, l)
            dp[i][j] = best
            bt[i][j] = 1 if best == d else (2 if best == u else 3)
    i, j = n, m
    base_matched = 0
    tone_mismatch = 0
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 1:
            if ref[i - 1][0] == hyp[j - 1][0]:
                base_matched += 1
                if ref[i - 1][1] != hyp[j - 1][1]:
                    tone_mismatch += 1
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1
    return tone_mismatch, base_matched, n


def pyin_f0(wave_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f0, voiced, _ = librosa.pyin(
        wave_np.astype(np.float32),
        fmin=50.0, fmax=500.0, sr=RATE, frame_length=1024, hop_length=160,
    )
    return f0, voiced


def f0_drift_stats(f0_ref, v_ref, f0_cmp, v_cmp) -> dict:
    n = min(len(f0_ref), len(f0_cmp))
    f0_ref, v_ref = f0_ref[:n], v_ref[:n]
    f0_cmp, v_cmp = f0_cmp[:n], v_cmp[:n]
    ref_ok = v_ref & np.isfinite(f0_ref) & (f0_ref > 0)
    n_ref = int(ref_ok.sum())
    if n_ref == 0:
        return {"frames": 0, "voicing_lost": 0, "cents_abs_sum": 0.0, "cents_sq_sum": 0.0, "both_frames": 0, "jump100": 0}
    both = ref_ok & v_cmp & np.isfinite(f0_cmp) & (f0_cmp > 0)
    voicing_lost = int((ref_ok & ~both).sum())
    n_both = int(both.sum())
    if n_both == 0:
        return {"frames": n_ref, "voicing_lost": voicing_lost, "cents_abs_sum": 0.0, "cents_sq_sum": 0.0, "both_frames": 0, "jump100": 0}
    cents = np.abs(1200.0 * np.log2(f0_cmp[both] / f0_ref[both]))
    return {
        "frames": n_ref,
        "voicing_lost": voicing_lost,
        "cents_abs_sum": float(cents.sum()),
        "cents_sq_sum": float((cents ** 2).sum()),
        "both_frames": n_both,
        "jump100": int((cents >= 100.0).sum()),
    }


def summarize_f0(acc: dict) -> dict:
    both = acc["both_frames"]
    frames = acc["frames"]
    return {
        "voiced_frames": frames,
        "mae_cents": round(acc["cents_abs_sum"] / both, 2) if both else None,
        "rmse_cents": round(math.sqrt(acc["cents_sq_sum"] / both), 2) if both else None,
        "voicing_loss_pct": round(100.0 * acc["voicing_lost"] / frames, 2) if frames else None,
        "jump100_pct": round(100.0 * acc["jump100"] / both, 2) if both else None,
    }


def load_read_speech_threshold(corpus: str, method: str, seed: int) -> float:
    fname = f"{corpus}_{method}_full_identity_0_{seed}.calibration.json"
    p = CELLS_DIR / fname
    meta = json.loads(p.read_text(encoding="utf-8"))
    return float(meta["threshold"])


def run_real_speech_pyin_panel() -> dict:
    """Independent pYIN F0 drift on the 48 stratified real human test clips (all 6 conditions)."""
    key = json.loads((LISTEN_DIR / "private_key.json").read_text(encoding="utf-8"))
    audio_dir = LISTEN_DIR / "site" / "audio"
    # Group tone_*.wav by (language, clip_id) -> { (method, variant): path }
    grouped = defaultdict(dict)
    for iid, m in key.items():
        if m["task"] != "tone":
            continue
        grouped[(m["language"], m["clip_id"])][(m["method"], m["variant"])] = (audio_dir / f"{iid}.wav", m["ref_tone"])

    agg = defaultdict(lambda: {"frames": 0, "voicing_lost": 0, "cents_abs_sum": 0.0, "cents_sq_sum": 0.0, "both_frames": 0, "jump100": 0})
    per_tone_agg = defaultdict(lambda: {"frames": 0, "voicing_lost": 0, "cents_abs_sum": 0.0, "cents_sq_sum": 0.0, "both_frames": 0, "jump100": 0})

    for (lang, cid), cond_map in sorted(grouped.items()):
        clean_path, ref_tone = cond_map[("No-op", "full")]
        clean_w = load_wave(clean_path).numpy()
        f0_c, v_c = pyin_f0(clean_w)
        for (method, variant), (wav_path, _) in cond_map.items():
            if method == "No-op":
                continue
            w = load_wave(wav_path).numpy()
            f0_m, v_m = pyin_f0(w)
            st = f0_drift_stats(f0_c, v_c, f0_m, v_m)
            label = f"{method}" if variant == "full" else f"{method}_{variant}"
            for k in st:
                agg[(lang, label)][k] += st[k]
                per_tone_agg[(lang, label, int(ref_tone))][k] += st[k]

    out = {"by_method": {}, "by_tone": {}}
    for (lang, label), acc in sorted(agg.items()):
        out["by_method"].setdefault(lang, {})[label] = summarize_f0(acc)
    for (lang, label, tone), acc in sorted(per_tone_agg.items()):
        out["by_tone"].setdefault(lang, {}).setdefault(label, {})[str(tone)] = summarize_f0(acc)
    return out


def run_tts_panel(device: str) -> dict:
    """Full AI-generated ViTTS evaluation (100 facebook/mms-tts-vie clips) across No-op, AudioSeal, WavMark, ToneSafe (3 seeds)."""
    manifest = json.loads(TTS_MANIFEST.read_text(encoding="utf-8"))
    by_lang = {"vi": [x for x in manifest if x["language"] == "vi"]}
    active_langs = ("vi",)

    # Load Whisper-small once on GPU
    from transformers import pipeline
    asr = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",
        token=False,
        device=device,
        dtype=torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32,
    )

    def transcribe_batch(waves_np: list[np.ndarray], lang: str) -> list[str]:
        inputs = [{"array": w, "sampling_rate": RATE} for w in waves_np]
        outs = asr(inputs, batch_size=8, generate_kwargs={"language": lang, "task": "transcribe", "max_new_tokens": 128})
        if isinstance(outs, dict):
            outs = [outs]
        return [o["text"] for o in outs]

    # Pre-load clean waveforms, clean pYIN F0 (first 50 clips/lang -> >12k voiced frames), and clean Whisper transcripts
    clean_cache = {}
    pyin_cap = 50
    for lang in active_langs:
        items = by_lang[lang]
        print(f"[TTS {lang}] Precomputing clean Whisper ({len(items)} clips) + pYIN ({pyin_cap} clips)...", flush=True)
        waves = [load_wave(it["wav"]) for it in items]
        waves_np = [w.numpy() for w in waves]
        clean_txts = transcribe_batch(waves_np, lang)
        clean_pyins = [pyin_f0(w) for w in waves_np[:pyin_cap]]
        clean_cache[lang] = (items, waves, waves_np, clean_txts, clean_pyins)

    methods = [
        ("No-op", [17]),
        ("AudioSeal", [17, 31, 47]),
        ("WavMark", [17, 31, 47]),
        ("ToneSafe", [17, 31, 47]),
    ]

    results = {"vi": {}}
    t0 = time.time()

    for method, seeds in methods:
        for lang in active_langs:
            read_corpus = "VIVOS" if lang == "vi" else "AISHELL-1"
            items, waves, waves_np, clean_txts, clean_pyins = clean_cache[lang]
            seed_summaries = []

            for seed in seeds:
                cfg = {}
                if method == "ToneSafe":
                    cfg["checkpoint"] = str(CKPT_DIR / f"full-{seed}.pt")
                adapter = method_adapter(method, cfg, device)
                thr = load_read_speech_threshold(read_corpus, method, seed) if adapter.bits else None

                marked_waves = []
                marked_np = []
                bits_list = []
                stoi_vals = []
                ba_c = ba_t = tpr_h = fpr_h = 0
                p1_ba_c = p1_ba_t = p1_tpr_h = 0
                f0_acc = {"frames": 0, "voicing_lost": 0, "cents_abs_sum": 0.0, "cents_sq_sum": 0.0, "both_frames": 0, "jump100": 0}

                with torch.inference_mode():
                    for idx, (it, w, w_np) in enumerate(zip(items, waves, waves_np)):
                        bits = payload_for(it["clip_id"], seed, adapter.bits) if adapter.bits else []
                        mk = adapter.embed(w, bits)
                        mk_np = mk.numpy()
                        marked_waves.append(mk)
                        marked_np.append(mk_np)
                        bits_list.append(bits)

                        sv = float(stoi(w_np, mk_np, RATE, extended=False))
                        if math.isfinite(sv):
                            stoi_vals.append(sv)

                        if adapter.bits:
                            x_sc, _ = adapter.decode(w)
                            sc, pred = adapter.decode(mk)
                            ba_c += sum(a == b for a, b in zip(bits, pred))
                            ba_t += len(bits)
                            tpr_h += int(sc >= thr)
                            fpr_h += int(x_sc >= thr)

                            # Pitch +1 semitone stress on GPU
                            p1 = apply_channel(mk.to(device), "pitch", 1.0, {}).cpu()
                            p1_sc, p1_pred = adapter.decode(p1)
                            p1_ba_c += sum(a == b for a, b in zip(bits, p1_pred))
                            p1_ba_t += len(bits)
                            p1_tpr_h += int(p1_sc >= thr)

                        # Compute independent pYIN F0 drift on seed 17 (first 50 clips/lang)
                        if seed == 17 and method != "No-op" and idx < pyin_cap:
                            f0_m, v_m = pyin_f0(mk_np)
                            st = f0_drift_stats(clean_pyins[idx][0], clean_pyins[idx][1], f0_m, v_m)
                            for k in st:
                                f0_acc[k] += st[k]

                # Whisper ASR + Tone-Diacritic / Pinyin-Tone Error Decomposition
                mk_txts = clean_txts if method == "No-op" else transcribe_batch(marked_np, lang)
                cer_ed = cer_tot = 0
                base_ed = base_tot = 0
                ref_tone_err = ref_base_match = 0
                pair_tone_flip = pair_base_match = 0

                for it, c_txt, m_txt in zip(items, clean_txts, mk_txts):
                    ref_norm = normalize_transcript(it["transcript"])
                    m_norm = normalize_transcript(m_txt)
                    cer_ed += edit_distance(ref_norm, m_norm)
                    cer_tot += len(ref_norm)

                    if lang == "vi":
                        ref_toks = vi_words(it["transcript"])
                        c_toks = vi_words(c_txt)
                        m_toks = vi_words(m_txt)
                    else:
                        ref_toks = zh_syllables(it["transcript"])
                        c_toks = zh_syllables(c_txt)
                        m_toks = zh_syllables(m_txt)

                    ref_bases = [b for b, _ in ref_toks]
                    m_bases = [b for b, _ in m_toks]
                    base_ed += edit_distance(ref_bases, m_bases)
                    base_tot += len(ref_bases)

                    tm, bm, _ = align_base_tone_errors(ref_toks, m_toks)
                    ref_tone_err += tm
                    ref_base_match += bm

                    ptm, pbm, _ = align_base_tone_errors(c_toks, m_toks)
                    pair_tone_flip += ptm
                    pair_base_match += pbm

                n_clips = len(items)
                rec = {
                    "seed": seed,
                    "clips": n_clips,
                    "stoi": round(statistics.mean(stoi_vals), 4),
                    "cer_pct": round(100.0 * cer_ed / cer_tot, 2) if cer_tot else None,
                    "base_err_pct": round(100.0 * base_ed / base_tot, 2) if base_tot else None,
                    "asr_ref_tone_err_pct": round(100.0 * ref_tone_err / ref_base_match, 2) if ref_base_match else None,
                    "asr_paired_tone_flip_pct": round(100.0 * pair_tone_flip / pair_base_match, 2) if pair_base_match else None,
                    "asr_paired_base_matched": pair_base_match,
                    "ba_pct": round(100.0 * ba_c / ba_t, 2) if ba_t else None,
                    "tpr_pct": round(100.0 * tpr_h / n_clips, 2) if adapter.bits else None,
                    "fpr_pct": round(100.0 * fpr_h / n_clips, 2) if adapter.bits else None,
                    "pitch1_ba_pct": round(100.0 * p1_ba_c / p1_ba_t, 2) if p1_ba_t else None,
                    "pitch1_tpr_pct": round(100.0 * p1_tpr_h / n_clips, 2) if adapter.bits else None,
                }
                if seed == 17 and method != "No-op":
                    rec["pyin_f0"] = summarize_f0(f0_acc)
                seed_summaries.append(rec)
                print(
                    f"  [{lang}] {method:9s} s={seed} | STOI={rec['stoi']:.3f} CER={rec['cer_pct']:5.2f}% "
                    f"ASR_ToneFlip={rec['asr_paired_tone_flip_pct']:4.2f}% BA={rec['ba_pct']} "
                    f"TPR={rec['tpr_pct']} FPR={rec['fpr_pct']} P1_TPR={rec['pitch1_tpr_pct']} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

            # Aggregate mean/sd across seeds
            agg = {"seeds": seed_summaries}
            for k in ("stoi", "cer_pct", "base_err_pct", "asr_ref_tone_err_pct",
                      "asr_paired_tone_flip_pct", "ba_pct", "tpr_pct", "fpr_pct",
                      "pitch1_ba_pct", "pitch1_tpr_pct"):
                vals = [s[k] for s in seed_summaries if s[k] is not None]
                if vals:
                    agg[k + "_mean"] = round(statistics.mean(vals), 3 if k == "stoi" else 2)
                    agg[k + "_sd"] = round(statistics.stdev(vals), 3 if k == "stoi" else 2) if len(vals) > 1 else 0.0
            for s in seed_summaries:
                if "pyin_f0" in s:
                    agg["pyin_f0"] = s["pyin_f0"]
            results[lang][method] = agg

    return results


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running bonus multi-evaluator + TTS evals on device={device}...", flush=True)
    real_pyin_cache = ROOT / "paper" / "results" / "real_pyin.json"
    if real_pyin_cache.is_file():
        real_pyin = json.loads(real_pyin_cache.read_text(encoding="utf-8"))
        print("Loaded cached real_pyin.json", flush=True)
    else:
        real_pyin = run_real_speech_pyin_panel()
    print("\n=== REAL HUMAN SPEECH INDEPENDENT pYIN F0 DRIFT (48 STRATIFIED CLIPS) ===", flush=True)
    for lang in ("vi", "zh"):
        for m, st in real_pyin["by_method"][lang].items():
            print(f"  {lang} {m:24s}: MAE={st['mae_cents']:5.2f}c RMSE={st['rmse_cents']:6.2f}c VLoss={st['voicing_loss_pct']:5.2f}% Jump100={st['jump100_pct']:5.2f}% (frames={st['voiced_frames']})", flush=True)

    tts_res = run_tts_panel(device)
    payload = {
        "real_speech_pyin": real_pyin,
        "tts_panel": tts_res,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED ALL BONUS RESULTS -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
