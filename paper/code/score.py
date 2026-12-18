"""Evaluate one registered method/channel cell and export clip-level sufficient statistics."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib
import json
import math
import random
import unicodedata
from pathlib import Path

import torch

from audio import RATE, apply_channel, load_wave, method_adapter
from protocol import FIELDS, METHODS, VARIANTS, read, save
from train import TONE_SIZE, ToneModel, read_data, resized_syllables


def payload_for(clip_id, seed, length):
    digest = hashlib.sha256(f"{seed}:{clip_id}".encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    return [rng.randrange(2) for _ in range(length)]


def normalize_transcript(text):
    text = unicodedata.normalize("NFC", text).casefold()
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")


def edit_distance(reference, produced):
    previous = list(range(len(produced) + 1))
    for i, source in enumerate(reference, 1):
        current = [i]
        for j, candidate in enumerate(produced, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (source != candidate)))
        previous = current
    return previous[-1]


def calibrate(scores, target=.01):
    if not scores or any(not math.isfinite(value) for value in scores):
        raise ValueError("Calibration requires finite scores on held-out negatives.")
    allowed = math.floor(target * len(scores))
    descending = sorted(scores, reverse=True)
    return math.nextafter(descending[allowed], math.inf)


def load_scorer(settings, language, device):
    path = settings["scorers"][language]
    state = torch.load(path, map_location=device, weights_only=True)
    if state["language"] != language or state["split"] != "scorer":
        raise ValueError(f"Checkpoint does not identify itself as the independent {language} scorer.")
    model = ToneModel(TONE_SIZE[language]).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


def tone_counts(clean, comparison, spans, model, device, floor):
    intervals = [(a, b) for a, b, _, _, _ in spans]
    if not intervals:
        return 0, 0, 0
    if intervals[-1][1] > clean.numel():
        raise ValueError("The aligned boundaries must use the resampled 16 kHz grid.")
    first = model(resized_syllables(clean, intervals).to(device)).softmax(-1)
    confidence, labels = first.max(-1)
    eligible = confidence >= floor
    if comparison.numel() != clean.numel():
        return 0, 0, 0
    second = model(resized_syllables(comparison, intervals).to(device)).softmax(-1)
    marked_confidence, predicted = second.max(-1)
    missing = eligible & (marked_confidence < floor)
    flips = eligible & ((labels != predicted) | missing)
    return int(flips.sum()), int(eligible.sum()), int(missing.sum())


def load_recognizer(settings, language, device, channel=None, method=None):
    if not settings.get("asr", {}).get(language):
        return None
    allowed = settings.get("asr_channels")
    if allowed is not None and channel is not None and channel not in allowed:
        return None
    if channel and channel.startswith("adaptive_") and method not in (None, "ToneSafe"):
        return None
    from transformers import pipeline

    kwargs = {"model": settings["asr"][language], "device": device}
    if str(device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        kwargs["dtype"] = torch.bfloat16
    return pipeline("automatic-speech-recognition", **kwargs)


def transcript(model, wave, language):
    text = model({"array": wave.cpu().numpy(), "sampling_rate": RATE},
                 generate_kwargs={"language": language, "task": "transcribe"})["text"]
    return normalize_transcript(text)


def _asr_cache_path(cache_dir, cache_key):
    return Path(cache_dir) / f"{hashlib.sha256(cache_key.encode()).hexdigest()}.txt"


def batch_transcribe(model, items, language, cache_dir, batch_size=32):
    """Transcribe [(key, wave_or_none), ...] using cache first and batched GPU inference for misses."""
    results = {}
    pending_keys = []
    pending_inputs = []
    seen_pending = set()
    for key, wave in items:
        if key in results:
            continue
        if cache_dir:
            p = _asr_cache_path(cache_dir, key)
            if p.is_file():
                results[key] = p.read_text(encoding="utf-8")
                continue
        if key not in seen_pending and wave is not None:
            seen_pending.add(key)
            pending_keys.append(key)
            pending_inputs.append({"array": wave.cpu().numpy(), "sampling_rate": RATE})
    if pending_inputs:
        outputs = model(
            pending_inputs,
            batch_size=batch_size,
            generate_kwargs={"language": language, "task": "transcribe", "max_new_tokens": 128},
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        for key, out in zip(pending_keys, outputs, strict=True):
            text = normalize_transcript(out["text"])
            results[key] = text
            if cache_dir:
                p = _asr_cache_path(cache_dir, key)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(f"{p.stem}.{random.randrange(1 << 30)}.tmp")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(p)
    return results


def quality_scores(clean, sample):
    if clean.numel() != sample.numel():
        return {}
    from pystoi import stoi

    reference = clean.cpu().numpy()
    comparison = sample.cpu().numpy()
    measures = []
    try:
        pesq_mod = importlib.import_module("pesq")
        measures.append((
            "pesq",
            lambda: pesq_mod.pesq(RATE, reference, comparison, "wb"),
            (ValueError, pesq_mod.PesqError),
        ))
    except ImportError:
        pass
    measures.append(("stoi", lambda: stoi(reference, comparison, RATE, extended=False), (ValueError,)))

    result = {}
    for name, measure, errors in measures:
        try:
            value = float(measure())
        except errors:
            continue
        if math.isfinite(value):
            result[name + "_sum"] = value
            result[name + "_count"] = 1
    return result


def method_settings(settings, args):
    base = dict(settings.get("watermarks", {}).get(args.method, {}))
    if args.checkpoint:
        base["checkpoint"] = str(args.checkpoint)
    return base


def _stratified_cap(clips, max_per_speaker, max_total=None):
    """Deterministically cap clips evenly across speakers (preserving all speakers)."""
    if not max_per_speaker and not max_total:
        return clips
    by_spk = {}
    for c in clips:
        by_spk.setdefault(c["speaker_id"], []).append(c)
    selected = []
    for spk in sorted(by_spk):
        group = sorted(by_spk[spk], key=lambda x: x["clip_id"])
        if max_per_speaker:
            group = group[:max_per_speaker]
        selected.extend(group)
    if max_total and len(selected) > max_total:
        # Round-robin across speakers up to max_total
        per_spk = {spk: sorted(by_spk[spk], key=lambda x: x["clip_id"]) for spk in sorted(by_spk)}
        picked = []
        idx = 0
        while len(picked) < max_total:
            added = False
            for spk in sorted(per_spk):
                if idx < len(per_spk[spk]):
                    picked.append(per_spk[spk][idx])
                    added = True
                    if len(picked) >= max_total:
                        break
            if not added:
                break
            idx += 1
        selected = picked
    return selected


def _cached_clean_channel(clean, corpus, channel, severity, clip_id, settings, device, gpu_channels):
    cache_dir = settings.get("clean_chan_cache_dir")
    if cache_dir:
        key = f"{corpus}:{channel}:{severity}:{clip_id}"
        p = Path(cache_dir) / f"{hashlib.sha256(key.encode()).hexdigest()}.wav"
        if p.is_file():
            return load_wave(p)
    if channel in gpu_channels and str(device).startswith("cuda"):
        out = apply_channel(clean.to(device), channel, severity, settings).cpu()
    else:
        out = apply_channel(clean, channel, severity, settings)
    if cache_dir:
        import soundfile as sf
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.stem}.{random.randrange(1 << 30)}.tmp.wav")
        sf.write(tmp, out.detach().cpu().numpy(), RATE, subtype="FLOAT")
        tmp.replace(p)
    return out


@torch.inference_mode()
def evaluate(args):
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = (args.method == "WavMark")
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    clips, spans = read_data(args.data)
    test = [c for c in clips if c["split"] == "test" and c["corpus"] == args.corpus]
    if not test:
        raise ValueError("No test clips for this corpus.")
    language = test[0]["language"]
    minimum = float(settings.get("min_seconds", 4))
    max_test_per_spk = settings.get("max_test_per_speaker")
    if max_test_per_spk and len(test) > 500:
        import soundfile as sf
        eligible_test = [c for c in test if sf.info(c["wav"]).frames >= minimum * RATE]
        test = _stratified_cap(eligible_test, int(max_test_per_spk))
    model = load_scorer(settings, language, args.device)
    recognizer = load_recognizer(settings, language, args.device, channel=args.channel, method=args.method)
    adapter = method_adapter(args.method, method_settings(settings, args), args.device)

    ckpt_tag = f"{args.checkpoint}:{Path(args.checkpoint).stat().st_mtime_ns}" if args.checkpoint else ""
    calib_meta = {"threshold": None, "negative_count": 0, "negative_hits": 0}
    if adapter.bits:
        calib_dir = settings.get("calib_cache_dir")
        calib_key = f"{language}:{args.method}:{args.variant}:{ckpt_tag}"
        calib_file = (
            Path(calib_dir) / f"{hashlib.sha256(calib_key.encode()).hexdigest()}.json"
            if calib_dir else None
        )
        if calib_file and calib_file.is_file():
            calib_meta = json.loads(calib_file.read_text(encoding="utf-8"))
        else:
            negatives = [c for c in clips if c["split"] == "calibration" and c["language"] == language]
            max_calib = settings.get("max_calib_clips")
            if max_calib:
                negatives = _stratified_cap(negatives, None, int(max_calib))
            calibration_scores = [adapter.decode(load_wave(c["wav"]))[0] for c in negatives]
            thr = calibrate(calibration_scores)
            calib_meta = {
                "threshold": thr,
                "negative_count": len(calibration_scores),
                "negative_hits": sum(value >= thr for value in calibration_scores),
            }
            if calib_file:
                calib_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = calib_file.with_name(f"{calib_file.stem}.{random.randrange(1 << 30)}.tmp")
                tmp.write_text(json.dumps(calib_meta, indent=2), encoding="utf-8")
                tmp.replace(calib_file)
    threshold = calib_meta["threshold"]
    quality_allowed = settings.get("quality_channels")
    compute_quality = ((quality_allowed is None) or (args.channel in quality_allowed)) and not (
        args.channel.startswith("adaptive_") and args.method != "ToneSafe"
    )
    gpu_channels = {"pitch", "resampling", "adaptive_global"}
    cpu_parallel_channels = {"mp3", "opus"}

    primary = []
    diagnostics = []
    # Process in chunks to keep RAM bounded while parallelizing CPU codecs/quality and batching Whisper
    chunk_size = 64
    asr_cache_dir = settings.get("asr_cache_dir")
    executor = ThreadPoolExecutor(max_workers=3) if (args.channel in cpu_parallel_channels or compute_quality) else None
    try:
        for start in range(0, len(test), chunk_size):
            chunk = test[start : start + chunk_size]
            loaded = []
            for clip in chunk:
                clean = load_wave(clip["wav"])
                if clean.numel() < minimum * RATE:
                    diagnostics.append({"clip_id": clip["clip_id"], "status": "short"})
                    continue
                bits = payload_for(clip["clip_id"], args.seed, adapter.bits)
                wm_cache_dir = settings.get("wavmark_embed_cache_dir") if args.method == "WavMark" else None
                if wm_cache_dir:
                    wm_key = f"{args.corpus}:{args.seed}:{clip['clip_id']}"
                    wp = Path(wm_cache_dir) / f"{hashlib.sha256(wm_key.encode()).hexdigest()}.wav"
                    if wp.is_file():
                        marked = load_wave(wp)
                    else:
                        marked = adapter.embed(clean, bits)
                        import soundfile as sf
                        wp.parent.mkdir(parents=True, exist_ok=True)
                        tmp = wp.with_name(f"{wp.stem}.{random.randrange(1 << 30)}.tmp.wav")
                        sf.write(tmp, marked.detach().cpu().numpy(), RATE, subtype="FLOAT")
                        tmp.replace(wp)
                else:
                    marked = adapter.embed(clean, bits)
                if marked.shape != clean.shape:
                    raise ValueError(f"Adapter changed clean alignment: {clip['clip_id']}")
                loaded.append((clip, clean, bits, marked))
            if not loaded:
                continue

            # Apply channel (cached clean channel halves ffmpeg/pitch/CREPE work across all 21 models & seeds!)
            if args.channel == "identity":
                edited_pairs = [(marked, clean) for _, clean, _, marked in loaded]
            elif args.channel in gpu_channels and str(args.device).startswith("cuda"):
                edited_pairs = [
                    (
                        apply_channel(marked.to(args.device), args.channel, args.severity, settings).cpu(),
                        _cached_clean_channel(clean, args.corpus, args.channel, args.severity, clip["clip_id"],
                                              settings, args.device, gpu_channels),
                    )
                    for clip, clean, _, marked in loaded
                ]
            elif args.channel in cpu_parallel_channels and executor is not None:
                futs = [
                    executor.submit(
                        lambda cl, m, c: (
                            apply_channel(m, args.channel, args.severity, settings),
                            _cached_clean_channel(c, args.corpus, args.channel, args.severity, cl["clip_id"],
                                                  settings, args.device, gpu_channels),
                        ),
                        clip,
                        marked,
                        clean,
                    )
                    for clip, clean, _, marked in loaded
                ]
                edited_pairs = [f.result() for f in futs]
            else:
                edited_pairs = [
                    (
                        apply_channel(marked, args.channel, args.severity, settings),
                        _cached_clean_channel(clean, args.corpus, args.channel, args.severity, clip["clip_id"],
                                              settings, args.device, gpu_channels),
                    )
                    for clip, clean, _, marked in loaded
                ]

            # Optional batched Whisper ASR for this chunk
            asr_texts = {}
            if recognizer:
                asr_items = []
                for (clip, clean, _, marked), (edited, edited_clean) in zip(loaded, edited_pairs, strict=True):
                    reference = normalize_transcript(clip["transcript"])
                    if not reference:
                        continue
                    ctrl_key = f"{args.corpus}:{language}:{args.channel}:{args.severity}:{clip['clip_id']}"
                    asr_items.append((ctrl_key, edited_clean))
                    if args.method == "No-op":
                        ed_key = ctrl_key
                    else:
                        ed_key = f"ed:{args.corpus}:{language}:{args.method}:{args.variant}:{ckpt_tag}:{args.channel}:{args.severity}:{args.seed}:{clip['clip_id']}"
                        asr_items.append((ed_key, edited))
                    if args.channel != "identity" and args.method != "No-op":
                        mk_key = f"marked:{args.corpus}:{language}:{args.method}:{args.variant}:{ckpt_tag}:{args.seed}:{clip['clip_id']}"
                        asr_items.append((mk_key, marked))
                asr_texts = batch_transcribe(recognizer, asr_items, language, asr_cache_dir, batch_size=8)

            # Optional parallel quality scores (PESQ + STOI)
            if compute_quality:
                if executor is not None:
                    q_futs = [
                        executor.submit(quality_scores, clean, edited)
                        for (_, clean, _, _), (edited, _) in zip(loaded, edited_pairs, strict=True)
                    ]
                    q_results = [f.result() for f in q_futs]
                else:
                    q_results = [
                        quality_scores(clean, edited)
                        for (_, clean, _, _), (edited, _) in zip(loaded, edited_pairs, strict=True)
                    ]
            else:
                q_results = [{} for _ in loaded]

            for (clip, clean, bits, marked), (edited, edited_clean), q_res in zip(
                loaded, edited_pairs, q_results, strict=True
            ):
                if bits:
                    x_cache_dir = settings.get("xscore_cache_dir")
                    if x_cache_dir and args.method == "WavMark":
                        x_key = f"{args.corpus}:{args.method}:{args.channel}:{args.severity}:{clip['clip_id']}"
                        xp = Path(x_cache_dir) / f"{hashlib.sha256(x_key.encode()).hexdigest()}.txt"
                        if xp.is_file():
                            x_score = float(xp.read_text(encoding="utf-8"))
                        else:
                            x_score, _ = adapter.decode(edited_clean)
                            xp.parent.mkdir(parents=True, exist_ok=True)
                            tmp = xp.with_name(f"{xp.stem}.{random.randrange(1 << 30)}.tmp")
                            tmp.write_text(repr(x_score), encoding="utf-8")
                            tmp.replace(xp)
                    else:
                        x_score, _ = adapter.decode(edited_clean)
                    score, prediction = adapter.decode(edited)
                    clean_score = score if args.channel == "identity" else None
                else:
                    x_score, score, clean_score, prediction = None, None, None, []
                tone_fields = {}
                if args.channel == "identity":
                    flipped, total, missing = tone_counts(clean, marked, spans[clip["clip_id"]], model, args.device,
                                                          settings.get("tone_confidence", 0.0))
                    tone_fields = {"tone_flips": flipped, "tone_total": total}
                elif args.channel == "voice_conversion":
                    missing = ""
                else:
                    flipped, total, missing = tone_counts(clean, edited, spans[clip["clip_id"]], model, args.device,
                                                          settings.get("tone_confidence", 0.0))
                    tone_fields = {"tone_flips": flipped, "tone_total": total}
                reference = normalize_transcript(clip["transcript"])
                asr = {}
                control_cer = ""
                clean_mark_cer = ""
                if recognizer and reference:
                    ctrl_key = f"{args.corpus}:{language}:{args.channel}:{args.severity}:{clip['clip_id']}"
                    control_text = asr_texts[ctrl_key]
                    if args.method == "No-op":
                        edited_text = control_text
                        marked_text = control_text
                    else:
                        ed_key = f"ed:{args.corpus}:{language}:{args.method}:{args.variant}:{ckpt_tag}:{args.channel}:{args.severity}:{args.seed}:{clip['clip_id']}"
                        edited_text = asr_texts[ed_key]
                        if args.channel == "identity":
                            marked_text = edited_text
                        else:
                            mk_key = f"marked:{args.corpus}:{language}:{args.method}:{args.variant}:{ckpt_tag}:{args.seed}:{clip['clip_id']}"
                            marked_text = asr_texts[mk_key]
                    asr["character_edits"] = edit_distance(reference, edited_text)
                    asr["character_total"] = len(reference)
                    control_cer = edit_distance(reference, control_text) / len(reference)
                    clean_mark_cer = edit_distance(reference, marked_text) / len(reference)
                recovery = {}
                if bits:
                    recovery = {
                        "bits_correct": sum(a == b for a, b in zip(bits, prediction)),
                        "bits_total": len(bits), "mark_detected": int(score >= threshold), "mark_total": 1,
                        "null_detected": int(x_score >= threshold), "null_total": 1,
                    }
                primary.append({
                    "speaker_id": clip["speaker_id"], "clip_id": clip["clip_id"], "corpus": args.corpus,
                    "method": args.method, "channel": args.channel, "severity": args.severity,
                    "variant": args.variant, "seed": args.seed, **recovery, **tone_fields,
                    **asr, **q_res,
                })
                diagnostics.append({
                    "clip_id": clip["clip_id"], "status": "scored", "marked_tone_missing": missing,
                    "decoded_bits": min(len(prediction), len(bits)), "clean_mark_detected":
                        int(clean_score >= threshold) if (bits and clean_score is not None) else "",
                    "attack_only_cer": control_cer,
                    "clean_mark_cer": clean_mark_cer,
                })
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    save(args.out, FIELDS, primary)
    save(args.out.with_suffix(".diagnostics.csv"), ("clip_id", "status", "marked_tone_missing",
         "decoded_bits", "clean_mark_detected", "attack_only_cer", "clean_mark_cer"), diagnostics)
    args.out.with_suffix(".calibration.json").write_text(json.dumps(calib_meta, indent=2), encoding="utf-8")


def merge(args):
    categories = ("human_flips", "human_total", "mos_sum", "mos_count")
    keys = ("corpus", "method", "variant", "channel", "seed", "clip_id")
    listening = {}
    for source in ([] if not args.listening else read(args.listening)):
        key = tuple(source[k] for k in keys)
        if key in listening:
            raise ValueError(f"Duplicate listening export row: {key}")
        listening[key] = {name: source.get(name, "") for name in categories}
    emitted = []
    registered = set()
    for path in args.cells:
        for row in read(path):
            key = tuple(row[k] for k in keys)
            pair = (*key, row["severity"])
            if pair in registered:
                raise ValueError(f"Duplicate input observation: {pair}")
            registered.add(pair)
            if float(row["severity"]) == 0:
                row.update(listening.pop(key, {}))
            emitted.append(row)
    if listening:
        raise ValueError(f"{len(listening)} listening observations have no matching clean scored clip.")
    save(args.out, FIELDS, emitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    cell = modes.add_parser("cell")
    cell.add_argument("--data", type=Path, required=True)
    cell.add_argument("--settings", type=Path, required=True)
    cell.add_argument("--method", choices=(*METHODS, "No-op"), required=True)
    cell.add_argument("--corpus", required=True)
    cell.add_argument("--variant", choices=VARIANTS, default="full")
    cell.add_argument("--channel", default="identity")
    cell.add_argument("--severity", type=float, default=0)
    cell.add_argument("--seed", type=int, default=17)
    cell.add_argument("--checkpoint", type=Path)
    cell.add_argument("--device", default="cuda")
    cell.add_argument("--out", type=Path, required=True)
    amalgamate = modes.add_parser("merge")
    amalgamate.add_argument("cells", nargs="+", type=Path)
    amalgamate.add_argument("--listening", type=Path)
    amalgamate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "cell":
        evaluate(args)
    else:
        merge(args)


if __name__ == "__main__":
    main()
