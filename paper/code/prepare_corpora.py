"""Download VIVOS & AISHELL-1, stage MFA corpora, and export ToneSafe manifests."""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path

import soundfile as sf

RATE = 16000
VIVOS_URL = "https://zenodo.org/record/7068130/files/vivos.tar.gz"
AISHELL_URL = "https://www.openslr.org/resources/33/data_aishell.tgz"

VI_TONE_MARKS = {
    "\u0300": 2,  # huyền (grave)
    "\u0301": 3,  # sắc (acute)
    "\u0309": 4,  # hỏi (hook above)
    "\u0303": 5,  # ngã (tilde)
    "\u0323": 6,  # nặng (dot below)
}
VI_VOWELS = set("aeiouyăâêôơư")
IPA_VOWEL_CHARS = set("aeiouyɑɒæɐəɚɛɜɝɞɪɨɯɵøœɶʉʊʌɤaɪaʊeɪoʊɔɪ")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def vietnamese_tone(syllable: str) -> tuple[int, int]:
    """Return (tone 1..6, eligible 0/1) from Vietnamese orthography."""
    token = unicodedata.normalize("NFC", syllable).strip().lower()
    if not token or token in {"<unk>", "spn", "sil"} or any(c.isdigit() for c in token):
        return 0, 0
    decomposed = unicodedata.normalize("NFD", token)
    tone = 1
    found_marks = 0
    for ch in decomposed:
        if ch in VI_TONE_MARKS:
            tone = VI_TONE_MARKS[ch]
            found_marks += 1
    base_letters = "".join(c for c in decomposed if unicodedata.category(c)[0] == "L")
    if found_marks > 1 or not any(c in VI_VOWELS for c in base_letters):
        return 0, 0
    return tone, 1


def mandarin_tones(chars: list[str]) -> list[tuple[int, int]]:
    """Return per-character (tone 1..4, eligible 0/1) with neutral & sandhi filtering."""
    from pypinyin import Style, pinyin

    phrase = "".join(chars)
    pinyins = [item[0] for item in pinyin(phrase, style=Style.TONE3, neutral_tone_with_five=True)]
    raw_tones = []
    for ch, py in zip(chars, pinyins, strict=True):
        if not CJK_RE.fullmatch(ch) or not py or not py[-1].isdigit():
            raw_tones.append(0)
        else:
            t = int(py[-1])
            raw_tones.append(t if 1 <= t <= 4 else 0)
    results = []
    n = len(chars)
    for i, (ch, t) in enumerate(zip(chars, raw_tones, strict=True)):
        if t == 0:
            results.append((0, 0))
            continue
        # Flag standard tone sandhi contexts (一/不 and adjacent 3+3) as ineligible
        if ch in {"一", "不"}:
            results.append((0, 0))
            continue
        if t == 3 and ((i + 1 < n and raw_tones[i + 1] == 3) or (i > 0 and raw_tones[i - 1] == 3)):
            results.append((0, 0))
            continue
        results.append((t, 1))
    return results


def is_vowel_phone(label: str) -> bool:
    clean = label.strip().lower()
    if not clean or clean in {"", "sil", "sp", "spn", "<eps>"}:
        return False
    base = "".join(c for c in unicodedata.normalize("NFD", clean) if unicodedata.category(c)[0] == "L")
    return any(c in IPA_VOWEL_CHARS for c in base)


def parse_textgrid(path: Path) -> dict[str, list[tuple[float, float, str]]]:
    """Parse a Praat TextGrid (long format) into {tier_name: [(xmin, xmax, text), ...]}."""
    text = path.read_text(encoding="utf-8", errors="replace")
    tiers: dict[str, list[tuple[float, float, str]]] = {}
    blocks = re.split(r"\bitem\s*\[\d+\]\s*:", text)
    for block in blocks[1:]:
        name_m = re.search(r'name\s*=\s*"([^"]*)"', block)
        if not name_m:
            continue
        tier_name = name_m.group(1).strip().lower()
        intervals = []
        for m in re.finditer(
            r'xmin\s*=\s*([0-9.eE+-]+)\s+xmax\s*=\s*([0-9.eE+-]+)\s+text\s*=\s*"([^"]*)"',
            block,
        ):
            xmin, xmax, label = float(m.group(1)), float(m.group(2)), m.group(3).strip()
            if label:
                intervals.append((xmin, xmax, label))
        tiers[tier_name] = intervals
    return tiers


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"Already downloaded: {dest}")
        return
    print(f"Downloading {url} -> {dest}")
    subprocess.run(["curl", "-L", "-C", "-", "--fail", "-o", str(dest), url], check=True)


def cmd_download(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if "vivos" in args.corpora:
        vivos_tgz = out / "vivos.tar.gz"
        download_file(VIVOS_URL, vivos_tgz)
        vivos_dir = out / "vivos"
        if not (vivos_dir / "train").is_dir():
            print(f"Extracting {vivos_tgz} ...")
            with tarfile.open(vivos_tgz, "r:gz") as tf:
                tf.extractall(out)
    if "aishell1" in args.corpora:
        ai_tgz = out / "data_aishell.tgz"
        download_file(AISHELL_URL, ai_tgz)
        ai_dir = out / "data_aishell"
        if not (ai_dir / "transcript").is_dir():
            print(f"Extracting {ai_tgz} ...")
            with tarfile.open(ai_tgz, "r:gz") as tf:
                tf.extractall(out)
        wav_root = ai_dir / "wav"
        done_flag = wav_root / ".extracted_speakers"
        if not done_flag.is_file():
            for sub_tgz in sorted(wav_root.glob("*.tar.gz")):
                with tarfile.open(sub_tgz, "r:gz") as tf:
                    tf.extractall(wav_root)
            done_flag.write_text("ok\n", encoding="utf-8")
    print("Download & extraction complete.")


def _stage_wav(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    info = sf.info(src)
    if info.samplerate == RATE and info.channels == 1 and src.suffix.lower() == ".wav":
        try:
            dst.symlink_to(src.resolve())
            return
        except OSError:
            shutil.copy2(src, dst)
            return
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src),
         "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", str(dst)],
        check=True,
    )


def cmd_stage_mfa(args):
    raw = args.raw
    mfa_in = args.mfa_in
    wav_store = args.wav_out
    meta = []

    if "vivos" in args.corpora:
        vivos_dir = raw / "vivos"
        for official in ("train", "test"):
            prompts = {}
            with (vivos_dir / official / "prompts.txt").open(encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(None, 1)
                    if len(parts) == 2:
                        prompts[parts[0]] = parts[1].strip()
            for wav_path in sorted((vivos_dir / official / "waves").rglob("*.wav")):
                utt_id = wav_path.stem
                if utt_id not in prompts:
                    continue
                spk = wav_path.parent.name
                transcript = unicodedata.normalize("NFC", prompts[utt_id]).strip().lower()
                tokens = [re.sub(r"[^\w]", "", w) for w in transcript.split()]
                tokens = [w for w in tokens if w]
                if not tokens:
                    continue
                clip_id = f"vivos_{utt_id}"
                rel_wav = Path("wavs") / "VIVOS" / spk / f"{clip_id}.wav"
                abs_wav = wav_store / rel_wav
                _stage_wav(wav_path, abs_wav)
                spk_mfa = mfa_in / "vi" / spk
                spk_mfa.mkdir(parents=True, exist_ok=True)
                link_wav = spk_mfa / f"{clip_id}.wav"
                if not link_wav.exists():
                    link_wav.symlink_to(abs_wav.resolve())
                (spk_mfa / f"{clip_id}.lab").write_text(" ".join(tokens) + "\n", encoding="utf-8")
                meta.append({
                    "clip_id": clip_id, "corpus": "VIVOS", "language": "vi",
                    "speaker_id": f"VIVOS_{spk}", "official_split": official,
                    "wav": str(rel_wav).replace("\\", "/"), "transcript": " ".join(tokens),
                })

    if "aishell1" in args.corpora:
        ai_dir = raw / "data_aishell"
        prompts = {}
        with (ai_dir / "transcript" / "aishell_transcript_v0.8.txt").open(encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    prompts[parts[0]] = parts[1].strip()
        for official in ("train", "dev", "test"):
            split_root = ai_dir / "wav" / official
            if not split_root.is_dir():
                continue
            for wav_path in sorted(split_root.rglob("*.wav")):
                utt_id = wav_path.stem
                if utt_id not in prompts:
                    continue
                spk = wav_path.parent.name
                raw_text = unicodedata.normalize("NFC", prompts[utt_id]).strip()
                chars = CJK_RE.findall(raw_text)
                if not chars:
                    continue
                clip_id = f"aishell_{utt_id}"
                rel_wav = Path("wavs") / "AISHELL-1" / spk / f"{clip_id}.wav"
                abs_wav = wav_store / rel_wav
                _stage_wav(wav_path, abs_wav)
                spk_mfa = mfa_in / "zh" / spk
                spk_mfa.mkdir(parents=True, exist_ok=True)
                link_wav = spk_mfa / f"{clip_id}.wav"
                if not link_wav.exists():
                    link_wav.symlink_to(abs_wav.resolve())
                # Space-separate Hanzi characters so MFA aligns each syllable 1-to-1
                (spk_mfa / f"{clip_id}.lab").write_text(" ".join(chars) + "\n", encoding="utf-8")
                meta.append({
                    "clip_id": clip_id, "corpus": "AISHELL-1", "language": "zh",
                    "speaker_id": f"AISHELL_{spk}", "official_split": official,
                    "wav": str(rel_wav).replace("\\", "/"), "transcript": "".join(chars),
                })

    meta_path = mfa_in / "staged_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Staged {len(meta)} clips -> {meta_path}")


def assign_splits(records: list[dict], seed: int = 42) -> dict[tuple[str, str], str]:
    """Deterministically partition speakers per corpus into teacher/scorer/dev/calibration/test."""
    rng = random.Random(seed)
    by_corpus_official: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in records:
        by_corpus_official[(r["corpus"], r["official_split"])].add(r["speaker_id"])

    mapping: dict[tuple[str, str], str] = {}
    corpora = sorted({r["corpus"] for r in records})
    for corpus in corpora:
        for spk in sorted(by_corpus_official[(corpus, "test")]):
            mapping[(corpus, spk)] = "test"
        non_test = sorted(
            by_corpus_official[(corpus, "train")] | by_corpus_official[(corpus, "dev")]
        )
        rng.shuffle(non_test)
        n = len(non_test)
        n_cal = max(2, round(0.08 * n))
        n_dev = max(2, round(0.08 * n))
        rem = n - n_cal - n_dev
        n_teacher = rem // 2
        for i, spk in enumerate(non_test):
            if i < n_cal:
                split = "calibration"
            elif i < n_cal + n_dev:
                split = "dev"
            elif i < n_cal + n_dev + n_teacher:
                split = "teacher"
            else:
                split = "scorer"
            mapping[(corpus, spk)] = split
    return mapping


def _find_nucleus(w_start: int, w_end: int, phones: list[tuple[int, int, str]]) -> tuple[int, int]:
    vowels = [(max(w_start, ps), min(w_end, pe))
              for ps, pe, lbl in phones
              if pe > w_start and ps < w_end and is_vowel_phone(lbl)]
    vowels = [(s, e) for s, e in vowels if e > s]
    if vowels:
        u = min(s for s, _ in vowels)
        v = max(e for _, e in vowels)
        if w_start <= u < v <= w_end:
            return u, v
    # Fallback: central 60% of the syllable
    dur = w_end - w_start
    u = w_start + dur // 5
    v = max(u + 1, w_end - dur // 5)
    return min(u, w_end - 1), min(v, w_end)


def cmd_build_manifest(args):
    records = json.loads(args.meta.read_text(encoding="utf-8"))
    split_map = assign_splits(records, seed=args.seed)

    # Index all TextGrids by stem (clip_id)
    tg_index = {p.stem: p for p in args.textgrids.rglob("*.TextGrid")}
    print(f"Found {len(tg_index)} TextGrid files under {args.textgrids}")

    clip_rows = []
    syl_rows = []
    stats = defaultdict(int)

    for r in records:
        cid = r["clip_id"]
        tg_path = tg_index.get(cid)
        if tg_path is None:
            stats["missing_textgrid"] += 1
            continue
        wav_path = args.root / r["wav"]
        if not wav_path.is_file():
            stats["missing_wav"] += 1
            continue
        n_samples = sf.info(wav_path).frames
        tiers = parse_textgrid(tg_path)
        words = tiers.get("words") or tiers.get("word") or []
        phones_raw = tiers.get("phones") or tiers.get("phone") or []
        if not words:
            stats["empty_alignment"] += 1
            continue
        phones = [
            (max(0, int(round(s * RATE))), min(n_samples, int(round(e * RATE))), lbl)
            for s, e, lbl in phones_raw
        ]

        lang = r["language"]
        if lang == "zh":
            aligned_chars = [w for _, _, w in words]
            zh_labels = mandarin_tones(aligned_chars)
        else:
            zh_labels = None

        clip_syls = []
        prev_end = 0
        for idx, (xmin, xmax, label) in enumerate(words):
            a = max(prev_end, int(round(xmin * RATE)))
            b = min(n_samples, int(round(xmax * RATE)))
            if b - a < 160:  # <10ms degenerate interval
                continue
            u, v = _find_nucleus(a, b, phones)
            if not (0 <= a <= u < v <= b):
                continue
            if lang == "vi":
                tone, elig = vietnamese_tone(label)
            else:
                tone, elig = zh_labels[idx]
            clip_syls.append({
                "clip_id": cid,
                "start_sample": a,
                "end_sample": b,
                "nucleus_start": u,
                "nucleus_end": v,
                "tone": tone,
                "eligible": elig,
            })
            prev_end = b
            stats[f"{lang}_eligible_{elig}"] += 1

        if not clip_syls:
            stats["no_valid_syllables"] += 1
            continue

        split = split_map[(r["corpus"], r["speaker_id"])]
        clip_rows.append({
            "clip_id": cid,
            "corpus": r["corpus"],
            "language": lang,
            "speaker_id": r["speaker_id"],
            "source_id": cid,
            "split": split,
            "wav": r["wav"],
            "transcript": r["transcript"],
        })
        syl_rows.extend(clip_syls)
        stats[f"{r['corpus']}_{split}_clips"] += 1

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "clips.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=("clip_id", "corpus", "language", "speaker_id", "source_id", "split", "wav", "transcript")
        )
        w.writeheader()
        w.writerows(clip_rows)
    with (args.out / "syllables.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=("clip_id", "start_sample", "end_sample", "nucleus_start", "nucleus_end", "tone", "eligible")
        )
        w.writeheader()
        w.writerows(syl_rows)
    summary = {"total_clips": len(clip_rows), "total_syllables": len(syl_rows), **dict(sorted(stats.items()))}
    (args.out / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download")
    dl.add_argument("--out", type=Path, required=True)
    dl.add_argument("--corpora", nargs="+", choices=("vivos", "aishell1"), default=["vivos", "aishell1"])

    st = sub.add_parser("stage-mfa")
    st.add_argument("--raw", type=Path, required=True)
    st.add_argument("--mfa-in", type=Path, required=True)
    st.add_argument("--wav-out", type=Path, required=True)
    st.add_argument("--corpora", nargs="+", choices=("vivos", "aishell1"), default=["vivos", "aishell1"])

    bm = sub.add_parser("build-manifest")
    bm.add_argument("--meta", type=Path, required=True)
    bm.add_argument("--textgrids", type=Path, required=True)
    bm.add_argument("--root", type=Path, required=True)
    bm.add_argument("--out", type=Path, required=True)
    bm.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "stage-mfa":
        cmd_stage_mfa(args)
    else:
        cmd_build_manifest(args)


if __name__ == "__main__":
    main()
