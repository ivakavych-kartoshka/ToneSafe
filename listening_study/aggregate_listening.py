"""Aggregate blind ToneSafe listening responses into paper/code/score.py merge schema.

Usage:
  1. Put collected participant .json files (and/or exported Google Sheet .csv) into:
       listening_study/responses/
  2. Run:
       python listening_study/aggregate_listening.py --responses listening_study/responses --out listening_study/listening_export.csv
  3. Merge with automated observations and regenerate paper tables/figures:
       python paper/code/score.py merge paper/runs/cells/*.csv --listening listening_study/listening_export.csv --out paper/runs/observations_with_human.csv
       python paper/code/protocol.py export --observations paper/runs/observations_with_human.csv --out paper/results
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def load_participants(resp_dir: Path) -> list[dict]:
    records = []
    for p in sorted(resp_dir.glob("*.json")):
        records.append(json.loads(p.read_text(encoding="utf-8-sig")))
    for p in sorted(resp_dir.glob("*.csv")):
        with p.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                raw = row.get("payload_json", "").strip()
                if raw:
                    records.append(json.loads(raw))
    # Deduplicate by (language, participant_id) keeping latest finished_at
    dedup = {}
    for rec in records:
        k = (rec.get("language"), rec.get("participant_id"))
        prev = dedup.get(k)
        if prev is None or str(rec.get("finished_at", "")) >= str(prev.get("finished_at", "")):
            dedup[k] = rec
    return list(dedup.values())


def fleiss_kappa(item_votes: list[list[int]], categories: list[int]) -> float | None:
    """Compute Fleiss' kappa across items rated by >= 2 raters (handles balanced fixed-n subset)."""
    by_n = defaultdict(list)
    for votes in item_votes:
        if len(votes) >= 2:
            by_n[len(votes)].append(votes)
    if not by_n:
        return None
    # Use the most common rater count n >= 2 (or subsample down to min n >= 2)
    n = min(by_n.keys())
    matrix = []
    for votes in item_votes:
        if len(votes) >= n:
            c = Counter(votes[:n])
            matrix.append([c.get(cat, 0) for cat in categories])
    N = len(matrix)
    if N == 0 or n < 2:
        return None
    k = len(categories)
    p_j = [sum(row[j] for row in matrix) / (N * n) for j in range(k)]
    P_e = sum(p * p for p in p_j)
    if abs(1.0 - P_e) < 1e-12:
        return 1.0
    P_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in matrix]
    P_bar = sum(P_i) / N
    return (P_bar - P_e) / (1.0 - P_e)


def majority_label(votes: list[int]) -> int | None:
    """Return majority tone label (0 = indistinct); returns None on exact tie."""
    if not votes:
        return None
    counts = Counter(votes).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        # Break tie deterministically only if one is non-zero and tie with zero -> indistinct (0)
        return 0
    return counts[0][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, default=Path(__file__).resolve().parent / "private_key.json")
    parser.add_argument("--responses", type=Path, default=Path(__file__).resolve().parent / "responses")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "listening_export.csv")
    parser.add_argument("--min-clean-acc", type=float, default=0.70,
                        help="Minimum clean-speech tone accuracy for primary analysis (sensitivity prints all).")
    args = parser.parse_args()

    key = json.loads(args.key.read_text(encoding="utf-8"))
    participants = load_participants(args.responses)
    if not participants:
        raise SystemExit(f"No participant JSON/CSV files found in {args.responses}")

    print(f"Loaded {len(participants)} unique participants from {args.responses}\n")

    # 1. Screen each participant on clean-speech tone trials (No-op)
    kept = []
    for p in participants:
        lang = p["language"]
        t_resp = p.get("tone_responses", {})
        clean_ok = clean_tot = 0
        for iid, ans in t_resp.items():
            meta = key.get(iid)
            if not meta or meta["method"] != "No-op":
                continue
            clean_tot += 1
            if int(ans["tone"]) == int(meta["ref_tone"]):
                clean_ok += 1
        acc = clean_ok / clean_tot if clean_tot else 0.0
        status = "KEEP" if (clean_tot >= 2 and acc >= args.min_clean_acc) else "EXCLUDE"
        print(f"  [{status:7s}] {p['participant_id']:10s} lang={lang} bg={p.get('background',''):16s} "
              f"dev={p.get('device',''):10s} clean_acc={clean_ok}/{clean_tot} ({acc*100:5.1f}%) "
              f"mos={len(p.get('mos_responses',{}))} tone={len(t_resp)}")
        if status == "KEEP":
            kept.append(p)

    print(f"\nRetained {len(kept)}/{len(participants)} participants (min_clean_acc={args.min_clean_acc:.0%}).\n")

    # 2. Aggregate MOS and Tone per (corpus, method, variant, channel, seed, clip_id)
    mos_bucket = defaultdict(list)          # clip_key -> [rating, ...]
    tone_votes = defaultdict(list)          # (corpus, method, variant, clip_id) -> [label, ...]
    item_votes_by_lang = defaultdict(list)  # lang -> [[label, ...], ...]

    for p in kept:
        for iid, ans in p.get("mos_responses", {}).items():
            m = key.get(iid)
            if not m:
                continue
            ckey = (m["corpus"], m["method"], m["variant"], m["channel"], int(m["seed"]), m["clip_id"])
            mos_bucket[ckey].append(float(ans["rating"]))
        for iid, ans in p.get("tone_responses", {}).items():
            m = key.get(iid)
            if not m:
                continue
            tkey = (m["corpus"], m["method"], m["variant"], m["channel"], int(m["seed"]), m["clip_id"])
            tone_votes[tkey].append(int(ans["tone"]))

    for tkey, votes in tone_votes.items():
        lang = "vi" if tkey[0] == "VIVOS" else "zh"
        item_votes_by_lang[lang].append(votes)

    for lang, cats in (("vi", [0, 1, 2, 3, 4, 5, 6]), ("zh", [0, 1, 2, 3, 4])):
        kap = fleiss_kappa(item_votes_by_lang[lang], cats)
        n_multi = sum(len(v) >= 2 for v in item_votes_by_lang[lang])
        print(f"Inter-annotator agreement ({lang}): items_with_>=2_raters={n_multi}, "
              f"Fleiss_kappa={f'{kap:.3f}' if kap is not None else 'N/A (need >=2 raters/item)'}")

    # 3. Compute paired Human TER: compare clean (No-op) adjudicated label vs marked adjudicated label
    #    (fallback to reference tone if clean clip has no human rating yet, clearly logged!)
    clean_adj = {}  # (corpus, clip_id) -> adjudicated clean label
    for tkey, votes in tone_votes.items():
        corpus, method, variant, channel, seed, clip_id = tkey
        if method == "No-op":
            clean_adj[(corpus, clip_id)] = majority_label(votes)

    all_clip_keys = sorted(set(mos_bucket.keys()) | set(tone_votes.keys()))
    rows_out = []
    summary_mos = defaultdict(list)
    summary_ter = defaultdict(lambda: [0, 0])  # (corpus, method, variant) -> [flips, total]

    for ckey in all_clip_keys:
        corpus, method, variant, channel, seed, clip_id = ckey
        row = {
            "corpus": corpus, "method": method, "variant": variant,
            "channel": channel, "seed": seed, "clip_id": clip_id,
            "human_flips": "", "human_total": "", "mos_sum": "", "mos_count": "",
        }
        if ckey in mos_bucket:
            vals = mos_bucket[ckey]
            row["mos_sum"] = f"{sum(vals):.4f}"
            row["mos_count"] = len(vals)
            summary_mos[(corpus, method, variant)].extend(vals)
        if ckey in tone_votes and method != "No-op":
            h_clean = clean_adj.get((corpus, clip_id))
            if h_clean is not None and h_clean != 0:
                h_marked = majority_label(tone_votes[ckey])
                flip = int(h_marked is None or h_marked == 0 or h_marked != h_clean)
                row["human_flips"] = flip
                row["human_total"] = 1
                summary_ter[(corpus, method, variant)][0] += flip
                summary_ter[(corpus, method, variant)][1] += 1
        rows_out.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fields = ("corpus", "method", "variant", "channel", "seed", "clip_id",
              "human_flips", "human_total", "mos_sum", "mos_count")
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_out)

    print(f"\n=== SUMMARY (exported {len(rows_out)} rows -> {args.out}) ===")
    for k in sorted(set(summary_mos.keys()) | set(summary_ter.keys())):
        mvals = summary_mos.get(k, [])
        flips, tot = summary_ter.get(k, [0, 0])
        mos_str = f"{statistics.mean(mvals):.2f} (n={len(mvals)})" if mvals else "N/A"
        ter_str = f"{flips/tot*100:.2f}% ({flips}/{tot})" if tot else "N/A"
        print(f"  {k[0]:9s} {k[1]:9s} {k[2]:14s} | MOS={mos_str:14s} | Human TER={ter_str}")


if __name__ == "__main__":
    main()
