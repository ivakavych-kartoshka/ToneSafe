"""Evaluate one registered method/channel cell and export clip-level sufficient statistics."""
from __future__ import annotations

import argparse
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


def load_recognizer(settings, language, device):
    if not settings.get("asr", {}).get(language):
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


def cached_transcript(model, wave, language, cache_dir, cache_key):
    if cache_dir:
        path = Path(cache_dir) / f"{hashlib.sha256(cache_key.encode()).hexdigest()}.txt"
        if path.is_file():
            return path.read_text(encoding="utf-8")
        text = transcript(model, wave, language)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        return text
    return transcript(model, wave, language)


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


@torch.inference_mode()
def evaluate(args):
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    clips, spans = read_data(args.data)
    test = [c for c in clips if c["split"] == "test" and c["corpus"] == args.corpus]
    if not test:
        raise ValueError("No test clips for this corpus.")
    language = test[0]["language"]
    model = load_scorer(settings, language, args.device)
    recognizer = load_recognizer(settings, language, args.device)
    adapter = method_adapter(args.method, method_settings(settings, args), args.device)
    negatives = [c for c in clips if c["split"] == "calibration" and c["language"] == language]
    calibration_scores = [adapter.decode(load_wave(c["wav"]))[0] for c in negatives] if adapter.bits else []
    threshold = calibrate(calibration_scores) if adapter.bits else None

    primary = []
    diagnostics = []
    for clip in test:
        clean = load_wave(clip["wav"])
        minimum = float(settings.get("min_seconds", 4))
        if clean.numel() < minimum * RATE:
            diagnostics.append({"clip_id": clip["clip_id"], "status": "short"})
            continue
        bits = payload_for(clip["clip_id"], args.seed, adapter.bits)
        marked = adapter.embed(clean, bits)
        if marked.shape != clean.shape:
            raise ValueError(f"Adapter changed clean alignment: {clip['clip_id']}")
        edited = apply_channel(marked, args.channel, args.severity, settings)
        edited_clean = apply_channel(clean, args.channel, args.severity, settings)
        x_score, _ = adapter.decode(edited_clean)
        score, prediction = adapter.decode(edited)
        clean_score, _ = adapter.decode(marked)
        tone_fields = {}
        if args.channel == "identity":
            flipped, total, missing = tone_counts(clean, marked, spans[clip["clip_id"]], model, args.device,
                                                  settings.get("tone_confidence", 0.0))
            tone_fields = {"tone_flips": flipped, "tone_total": total}
        elif args.channel == "voice_conversion":
            # Voice conversion requires independent re-alignment before paired TER.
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
            cache_dir = settings.get("asr_cache_dir")
            edited_text = transcript(recognizer, edited, language)
            asr["character_edits"] = edit_distance(reference, edited_text)
            asr["character_total"] = len(reference)
            ctrl_key = f"{args.corpus}:{language}:{args.channel}:{args.severity}:{clip['clip_id']}"
            control_text = cached_transcript(recognizer, edited_clean, language, cache_dir, ctrl_key)
            control_cer = edit_distance(reference, control_text) / len(reference)
            if args.channel == "identity":
                marked_text = edited_text
            else:
                mark_key = f"marked:{args.corpus}:{language}:{args.method}:{args.variant}:{args.seed}:{clip['clip_id']}"
                marked_text = cached_transcript(recognizer, marked, language, cache_dir, mark_key)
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
            **asr, **quality_scores(clean, edited),
        })
        diagnostics.append({
            "clip_id": clip["clip_id"], "status": "scored", "marked_tone_missing": missing,
            "decoded_bits": min(len(prediction), len(bits)), "clean_mark_detected":
                int(clean_score >= threshold) if bits else "", "attack_only_cer": control_cer,
            "clean_mark_cer": clean_mark_cer,
        })
    save(args.out, FIELDS, primary)
    save(args.out.with_suffix(".diagnostics.csv"), ("clip_id", "status", "marked_tone_missing",
         "decoded_bits", "clean_mark_detected", "attack_only_cer", "clean_mark_cer"), diagnostics)
    args.out.with_suffix(".calibration.json").write_text(json.dumps({
        "threshold": threshold, "negative_count": len(calibration_scores),
        "negative_hits": sum(value >= threshold for value in calibration_scores) if threshold is not None else 0,
    }, indent=2), encoding="utf-8")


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
