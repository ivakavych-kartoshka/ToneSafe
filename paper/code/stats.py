"""Paired speaker estimates, sign-flip tests and family-wise adjustment."""
from __future__ import annotations

import argparse
import itertools
import random
import statistics
from collections import defaultdict
from pathlib import Path

from protocol import METHODS, PRIMARY, PERCENT, RATIO, only, read_observations, save

STANDARD = {"mp3", "opus", "resampling", "pitch", "voice_conversion"}


def paired_speakers(left, right, metric, *, macro=False):
    keys = ("speaker_id", "clip_id", "seed", "channel", "severity")
    a, b = ({tuple(r[k] for k in keys): r for r in group} for group in (left, right))
    numerator, denominator = RATIO[metric]
    totals = defaultdict(lambda: [0.0, 0, 0.0, 0])
    for key in a.keys() & b.keys():
        one, two = a[key], b[key]
        if not one[denominator] or not two[denominator]:
            continue
        speaker, _, seed, family, severity = key
        cell = (speaker, seed, family, severity) if macro else (speaker, seed, "", 0)
        summary = totals[cell]
        summary[0] += one[numerator]
        summary[1] += one[denominator]
        summary[2] += two[numerator]
        summary[3] += two[denominator]
    by_family = defaultdict(list)
    for (speaker, seed, family, _), (a_hits, a_total, b_hits, b_total) in totals.items():
        by_family[speaker, seed, family].append(a_hits / a_total - b_hits / b_total)
    by_seed = defaultdict(list)
    for (speaker, seed, _), values in by_family.items():
        by_seed[speaker, seed].append(statistics.mean(values))
    by_speaker = defaultdict(list)
    for (speaker, _), values in by_seed.items():
        by_speaker[speaker].append(statistics.mean(values))
    factor = 100 if metric in PERCENT else 1
    return [factor * statistics.mean(by_speaker[s]) for s in sorted(by_speaker)]


def inference(differences, seed):
    if len(differences) < 2:
        return {}
    rng = random.Random(seed)
    n = len(differences)
    observed = abs(sum(differences))
    threshold = max(0, observed - 1e-10)
    magnitudes = [abs(d) for d in differences]
    if n <= 15:
        extreme = sum(abs(sum(x * y for x, y in zip(magnitudes, signs))) >= threshold
                      for signs in itertools.product((-1, 1), repeat=n))
        probability = extreme / 2**n
    else:
        extreme = sum(abs(sum(d if rng.getrandbits(1) else -d for d in magnitudes)) >= threshold
                      for _ in range(10000))
        probability = (extreme + 1) / 10001
    bootstrap = [statistics.mean(rng.choices(differences, k=n)) for _ in range(2000)]
    lower, upper = (statistics.quantiles(bootstrap, n=40, method="inclusive")[i] for i in (0, 38))
    return {"difference": statistics.mean(differences), "lo": lower, "hi": upper, "p": probability}


def contrasts(observations, seed):
    out = []
    for language, corpus in PRIMARY.items():
        data = only(observations, corpus=corpus)
        clean = only(data, channel="identity")
        standard = [r for r in data if r["channel"] in STANDARD]
        definitions = [
            ("RQ1", "ter", name + " vs No-op", only(clean, method=name, variant="full"),
             only(clean, method="No-op", variant="full"), False)
            for name in METHODS[:-1]
        ]
        for variant in ("drop_all_tone", "drop_f0"):
            definitions.append(("RQ2", "ter", "full vs " + variant,
                                only(clean, method="ToneSafe", variant="full"),
                                only(clean, method="ToneSafe", variant=variant), False))
        definitions.append(("RQ3", "ba", "full vs drop_all_tone",
                            only(standard, method="ToneSafe", variant="full"),
                            only(standard, method="ToneSafe", variant="drop_all_tone"), True))
        for question, metric, description, left, right, macro in definitions:
            values = paired_speakers(left, right, metric, macro=macro)
            out.append({"family": question, "language": language, "metric": metric, "contrast": description,
                        "paired_speakers": len(values), **inference(values, seed)})
    for family in ("RQ1", "RQ2", "RQ3"):
        all_tests = [r for r in out if r["family"] == family]
        available = sorted((r for r in all_tests if "p" in r), key=lambda r: r["p"])
        minimum = 0.0
        for i, result in enumerate(available):
            minimum = max(minimum, min(1, (len(all_tests) - i) * result["p"]))
            result["p_holm"] = minimum
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=811)
    args = parser.parse_args()
    result = contrasts(read_observations(args.observations), args.seed)
    fields = ("family", "language", "metric", "contrast", "paired_speakers",
              "difference", "lo", "hi", "p", "p_holm")
    save(args.out, fields, result)


if __name__ == "__main__":
    main()
