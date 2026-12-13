"""Construct the comparison matrix and build manuscript assets from scored exports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ("AudioSeal", "WavMark", "Timbre", "SimpleMark", "ToneSafe")
CORPORA = {"VIVOS": "vi", "AISHELL-1": "zh", "VietMed": "vi", "ViTTS": "vi"}
PRIMARY = {"vi": "VIVOS", "zh": "AISHELL-1"}
VARIANTS = {
    "full": "Full",
    "drop_f0": "Drop pitch loss",
    "drop_tone": "Drop tone loss",
    "drop_band": "Drop band loss",
    "drop_all_tone": "Drop all tone losses",
    "drop_residual": "Drop residual loss",
    "drop_augmentation": "Drop augmentations",
}
RATIO = {
    "ter": ("tone_flips", "tone_total"),
    "human": ("human_flips", "human_total"),
    "cer": ("character_edits", "character_total"),
    "ba": ("bits_correct", "bits_total"),
    "tpr": ("mark_detected", "mark_total"),
    "fpr": ("null_detected", "null_total"),
    "mos": ("mos_sum", "mos_count"),
    "pesq": ("pesq_sum", "pesq_count"),
    "stoi": ("stoi_sum", "stoi_count"),
}
PERCENT = {"ter", "human", "cer", "ba", "tpr", "fpr"}
PAIR_KEYS = ("corpus", "method", "variant", "channel", "severity", "seed", "clip_id")
FIELDS = ("speaker_id", *PAIR_KEYS, *(f for pair in RATIO.values() for f in pair))


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save(path, keys, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def validate_manifest(clips, syllables, *, root):
    """Validate metadata before audio loading or experiment assignment."""
    if not clips or not syllables:
        raise ValueError("Provide nonempty clip and syllable manifests.")
    by_id = {}
    partitions = defaultdict(set)
    for clip in clips:
        key = clip["clip_id"]
        if not key or key in by_id:
            raise ValueError(f"Missing or duplicate clip ID: {key}")
        if CORPORA.get(clip["corpus"]) != clip["language"]:
            raise ValueError(f"Unexpected corpus/language: {key}")
        if clip["split"] not in {"teacher", "scorer", "dev", "calibration", "test"}:
            raise ValueError(f"Invalid split: {key}")
        if not all(clip[k].strip() for k in ("speaker_id", "source_id", "transcript")):
            raise ValueError(f"Missing speaker, source or transcription: {key}")
        if not (root / clip["wav"]).is_file():
            raise ValueError(f"Missing audio file: {key}")
        partitions[(clip["corpus"], "speaker", clip["speaker_id"])].add(clip["split"])
        partitions[(clip["language"], "source", clip["source_id"])].add(clip["split"])
        by_id[key] = clip
    conflicts = [k for k, splits in partitions.items() if len(splits) > 1]
    if conflicts:
        raise ValueError(f"Cross-split overlap in {len(conflicts)} speaker/source groups.")
    previous = {}
    for span in sorted(syllables, key=lambda item: (item["clip_id"], int(item["start_sample"]))):
        key = span["clip_id"]
        if key not in by_id:
            raise ValueError(f"Unknown clip for syllable: {key}")
        a, b = int(span["start_sample"]), int(span["end_sample"])
        u, v = int(span["nucleus_start"]), int(span["nucleus_end"])
        if not 0 <= a <= u < v <= b or a < previous.get(key, 0):
            raise ValueError(f"Invalid boundaries or overlapping syllables: {key}")
        previous[key] = b
        label = int(span["tone"])
        max_tone = 6 if by_id[key]["language"] == "vi" else 4
        if span["eligible"] not in {"0", "1"} or not 0 <= label <= max_tone:
            raise ValueError(f"Invalid tone or eligibility: {key}")
        if span["eligible"] == "1" and label == 0:
            raise ValueError(f"An eligible span needs a full category: {key}")
    return by_id


def plan(config):
    for corpus in config["corpora"]:
        for method in config["methods"]:
            for variant in config["variants"]:
                for channel, values in config["channels"].items():
                    for severity in values:
                        for seed in config["seeds"]:
                            yield {
                                "corpus": corpus, "language": CORPORA[corpus], "method": method,
                                "variant": variant, "channel": channel,
                                "severity": str(severity), "seed": seed,
                            }


def read_observations(path):
    observations = []
    used = set()
    for entry in read(path):
        row = dict(entry)
        row["seed"] = int(row["seed"])
        row["severity"] = float(row["severity"])
        key = tuple(str(row[k]).strip() for k in PAIR_KEYS)
        if key in used or any(not k for k in key) or not entry["speaker_id"].strip():
            raise ValueError(f"Missing or duplicate observation key: {key}")
        used.add(key)
        if not math.isfinite(row["severity"]):
            raise ValueError(f"Invalid severity: {key}")
        if row["corpus"] not in CORPORA or row["method"] not in (*METHODS, "No-op"):
            raise ValueError(f"Unknown corpus or method: {key}")
        if row["variant"] not in VARIANTS:
            raise ValueError(f"Unknown variant: {key}")
        for metric, (numerator, denominator) in RATIO.items():
            a = row.get(numerator, "").strip()
            b = row.get(denominator, "").strip()
            if not a and not b:
                row[numerator], row[denominator] = 0.0, 0
                continue
            if not a or not b:
                raise ValueError(f"Incomplete {metric} count pair: {key}")
            count, total = float(a), int(b)
            if not math.isfinite(count) or total < 0 or (total == 0 and count != 0):
                raise ValueError(f"Invalid {metric} counts: {key}")
            if metric in PERCENT:
                if not 0 <= count or (metric != "cer" and count > total):
                    raise ValueError(f"{metric} numerator outside allowed range: {key}")
            if metric in PERCENT and not count.is_integer():
                raise ValueError(f"{metric} requires integer counts: {key}")
            if metric == "stoi" and not -total <= count <= total:
                raise ValueError(f"STOI sum outside its range: {key}")
            if metric == "mos" and not total <= count <= 5 * total:
                raise ValueError(f"MOS sum outside 1–5 per rating: {key}")
            row[numerator], row[denominator] = count, total
        observations.append(row)
    return observations


def compute(rows, metric, *, macro_channel=False):
    numerator, denominator = RATIO[metric]
    buckets = defaultdict(lambda: [0.0, 0])
    for row in rows:
        grouping = (row["seed"], row["channel"], row["severity"]) if macro_channel else (row["seed"], "", 0)
        value = buckets[grouping]
        value[0] += row[numerator]
        value[1] += row[denominator]
    per_family = defaultdict(list)
    for (seed, channel, _), (value, count) in buckets.items():
        if count:
            per_family[seed, channel].append(value / count)
    per_seed = defaultdict(list)
    for (seed, _), estimates in per_family.items():
        per_seed[seed].append(statistics.mean(estimates))
    factor = 100 if metric in PERCENT else 1
    return {seed: factor * statistics.mean(estimates) for seed, estimates in per_seed.items()}


def only(observations, **criteria):
    return [row for row in observations if all(row[key] == value for key, value in criteria.items())]


def mean(estimates):
    return statistics.mean(estimates.values()) if estimates else None


def plot_value(estimates):
    value = mean(estimates)
    return f"{value:.6g}" if value is not None else "nan"


def display(estimates, *, bold=False, hearing=False):
    value = mean(estimates)
    if value is None:
        return r"\pending"
    if hearing:
        return f"{value:.2f}"
    if len(estimates) < 3:
        return f"{value:.2f} ({len(estimates)}s)"
    average = fr"\(\mathbf{{{value:.2f}}}\)" if bold else fr"\({value:.2f}\)"
    deviation = fr"\(\pm {statistics.stdev(estimates.values()):.2f}\)"
    return r"\shortstack[r]{" + average + r"\\" + deviation + "}"


def render_rows(path, labels, estimates, metrics, *, hearing=False, block_size=0):
    flags = ("ter", "human", "cer")
    lines = []
    for index, (label, row) in enumerate(zip(labels, estimates, strict=True)):
        edge = (index // block_size) * block_size if block_size else 0
        comparators = estimates[edge:edge + block_size] if block_size else estimates
        if block_size and index and index == edge:
            lines.append(r"\midrule")
        cells = []
        for column, current in enumerate(row):
            eligible = [mean(r[column]) for r in comparators if len(r[column]) >= 3]
            best = None
            if eligible and len(current) >= 3:
                choose = min if metrics[column] in flags else max
                best = choose(eligible)
            cells.append(display(current, bold=best is not None and mean(current) == best, hearing=hearing))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    path.write_text("\n".join([*lines, r"\bottomrule", ""]), encoding="utf-8")


def export(observations, destination, source=None):
    destination.mkdir(parents=True, exist_ok=True)

    def clean(method, language, metric, variant="full"):
        return compute(only(observations, corpus=PRIMARY[language], method=method,
                            variant=variant, channel="identity"), metric)

    def attacked(language, variant):
        subset = only(observations, corpus=PRIMARY[language], method="ToneSafe", variant=variant)
        standard = {"mp3", "opus", "resampling", "pitch", "voice_conversion"}
        return compute([row for row in subset if row["channel"] in standard], "ba", macro_channel=True)

    head = ("ter", "cer", "pesq", "stoi", "ba")
    hearing = ("human", "mos")
    languages = ("vi", "zh")
    main = [[clean(m, l, k) for l in languages for k in head] for m in METHODS]
    listening = [[clean(m, l, k) for l in languages for k in hearing] for m in METHODS]
    ablation = [[v for l in languages for v in
                 (clean("ToneSafe", l, "ter", a), clean("ToneSafe", l, "human", a), attacked(l, a))]
                for a in VARIANTS]
    render_rows(destination / "main_rows.tex", METHODS, main, head * 2)
    render_rows(destination / "listening_rows.tex", METHODS, listening, hearing * 2, hearing=True)
    render_rows(destination / "ablation_rows.tex", VARIANTS.values(), ablation, ("ter", "human", "ba") * 2)

    families = ("mp3", "opus", "resampling", "pitch", "voice_conversion")
    robust = []
    robust_labels = []
    for language, name in (("vi", "Vietnamese"), ("zh", "Mandarin")):
        for index, method in enumerate(METHODS):
            registered_method = only(observations, corpus=PRIMARY[language], method=method, variant="full")
            robust.append([compute(only(registered_method, channel=family), "ba", macro_channel=True)
                           for family in families])
            robust_labels.append(f"{name if index == 0 else ''} & {method}")
    render_rows(destination / "robustness_rows.tex", robust_labels, robust, ("ba",) * len(families),
                block_size=len(METHODS))

    gap = [{"method": i, **{f"{label}_{l}": plot_value(clean(m, l, k))
            for l in languages for label, k in (("auto", "ter"), ("human", "human"))}}
           for i, m in enumerate(METHODS)]
    ablates = [{"condition": i, **{l: plot_value(clean("ToneSafe", l, "ter", variant))
                 for l in languages}} for i, variant in enumerate(VARIANTS)]
    adaptive = []
    adaptive_estimates = []
    for shift in (0, 1, 2, 3):
        point = {"shift": shift}
        for language in languages:
            for name, channel in (("global", "adaptive_global"), ("target", "adaptive_target")):
                available = only(observations, corpus=PRIMARY[language], method="ToneSafe", variant="full")
                if shift == 0:
                    compared = only(available, channel="identity")
                else:
                    compared = [row for row in available if row["channel"] == channel
                                and abs(row["severity"]) == shift]
                estimates = compute(compared, "ba")
                point[f"{name}_{language}"] = plot_value(estimates)
                adaptive_estimates.append(estimates)
        adaptive.append(point)
    save(destination / "gap.csv", tuple(gap[0]), gap)
    save(destination / "ablation.csv", tuple(ablates[0]), ablates)
    save(destination / "adaptive.csv", tuple(adaptive[0]), adaptive)

    def ceiling(records, coordinate):
        available = [float(value) for row in records for key, value in row.items()
                     if key != coordinate and value != "nan"]
        return max(5, min(100, math.ceil((max(available, default=0) + 0.001) / 5) * 5))

    def all_ready(rows, minimum=3):
        return all(len(cell) >= minimum for row in rows for cell in row)

    def complete_standard(rows):
        expected = {(channel, float(severity)) for channel, values in registered["channels"].items()
                    if channel in families for severity in values}
        return all(expected <= {(r["channel"], r["severity"]) for r in rows
                                if r["seed"] == seed and r["bits_total"] > 0}
                   for seed in registered["seeds"])

    registered = json.loads((HERE / "configs" / "rq3.json").read_text(encoding="utf-8"))
    complete_robustness = all(complete_standard(only(observations, corpus=corpus, method=m, variant="full"))
                              for corpus in PRIMARY.values() for m in METHODS)
    complete_ablations = all(complete_standard(only(observations, corpus=corpus, method="ToneSafe", variant=a))
                             for corpus in PRIMARY.values() for a in VARIANTS)
    complete_gap = all(len(clean(m, l, "ter")) >= 3 and clean(m, l, "human")
                       for m in METHODS for l in languages)
    ablation_metrics_available = all(len(row[k]) >= 3 for row in ablation for k in (0, 2, 3, 5))
    adjudication_available = all(clean("ToneSafe", l, "human", a) for l in languages
                                  for a in ("full", "drop_f0", "drop_all_tone"))

    states = {
        "MainReady": all_ready(main), "ListenReady": all_ready(listening, 1),
        "GapReady": complete_gap,
        "AblationReady": complete_ablations and ablation_metrics_available and adjudication_available,
        "AdaptiveReady": all(len(e) >= 3 for e in adaptive_estimates),
        "RobustnessReady": all_ready(robust) and complete_robustness,
    }
    lines = []
    for name, state in states.items():
        lines.append(fr"\newif\if{name}")
        if state:
            lines.append(fr"\{name}true")
    for prefix, records, coordinate in (("Gap", gap, "method"), ("Ablation", ablates, "condition"),
                                        ("Adaptive", adaptive, "shift")):
        for variable in records[0]:
            if variable == coordinate:
                continue
            name = prefix + "".join(piece.title() for piece in variable.split("_")) + "Data"
            lines.append(fr"\newif\if{name}")
            if any(row[variable] != "nan" for row in records):
                lines.append(fr"\{name}true")
    lines += [fr"\def\GapYMax{{{ceiling(gap, 'method')}}}",
              fr"\def\AblationYMax{{{ceiling(ablates, 'condition')}}}"]
    (destination / "plot_state.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    provenance = {"observations": len(observations), "source_file": Path(source).name if source else None,
                  "sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None,
                  "complete_panels": states}
    (destination / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare")
    prepare.add_argument("--clips", required=True, type=Path)
    prepare.add_argument("--syllables", required=True, type=Path)
    prepare.add_argument("--root", type=Path, default=Path.cwd())
    prepare.add_argument("--out", type=Path, required=True)
    matrix = actions.add_parser("plan")
    matrix.add_argument("config", type=Path)
    matrix.add_argument("--out", type=Path, required=True)
    assets = actions.add_parser("export")
    assets.add_argument("--observations", type=Path)
    assets.add_argument("--out", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()
    if args.action == "prepare":
        clips, syllables = read(args.clips), read(args.syllables)
        records = validate_manifest(clips, syllables, root=args.root)
        args.out.mkdir(parents=True, exist_ok=True)
        for row in records.values():
            row["wav"] = str((args.root / row["wav"]).resolve())
        save(args.out / "clips.csv", tuple(clips[0]), records.values())
        save(args.out / "syllables.csv", tuple(syllables[0]), syllables)
    elif args.action == "plan":
        rows = list(plan(json.loads(args.config.read_text(encoding="utf-8"))))
        if not rows:
            raise ValueError("Configuration generated no jobs.")
        save(args.out, tuple(rows[0]), rows)
    else:
        records = read_observations(args.observations) if args.observations else []
        if args.observations and not records:
            raise ValueError("Observation CSV has no data rows.")
        export(records, args.out, args.observations)


if __name__ == "__main__":
    main()
