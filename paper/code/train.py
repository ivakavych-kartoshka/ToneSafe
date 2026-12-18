"""Training entry points for the syllable classifiers and ToneSafe ablations."""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import torchaudio.functional as AF
import torchaudio.transforms as AT

from audio import RATE, AudioSealAdapter, Unavailable, apply_channel, fixed_length, load_wave
from protocol import VARIANTS, read

CROP = 4 * RATE
HOP = 160
TONE_SIZE = {"vi": 6, "zh": 4}
_TRAIN_PITCH_CACHE: dict[tuple[float, str, torch.dtype], AT.PitchShift] = {}


class ToneModel(nn.Module):
    def __init__(self, categories):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 24, 41, stride=8, padding=20), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv1d(24, 48, 11, stride=4, padding=5), nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv1d(48, 96, 7, stride=4, padding=3), nn.GroupNorm(8, 96), nn.GELU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(384, categories),
        )

    def forward(self, wave):
        return self.encoder(wave[:, None, :])


def resized_syllables(wave, spans, size=8000):
    return torch.stack([F.interpolate(wave[a:b][None, None], size=size, mode="linear",
                                      align_corners=False)[0, 0] for a, b in spans])


def read_data(data):
    grouped = defaultdict(list)
    for span in read(data / "syllables.csv"):
        if span["eligible"] == "1":
            grouped[span["clip_id"]].append(tuple(int(span[k]) for k in (
                "start_sample", "end_sample", "nucleus_start", "nucleus_end", "tone")))
    for items in grouped.values():
        items.sort()
    return read(data / "clips.csv"), grouped


class ToneExamples(Dataset):
    def __init__(self, clips, syllables, language, split, cache_size=512):
        self.items = [(c["wav"], s) for c in clips if c["language"] == language and c["split"] == split
                      for s in syllables[c["clip_id"]]]
        self._cache_size = cache_size
        self._cache = OrderedDict()

    def _load(self, path):
        wave = self._cache.get(path)
        if wave is not None:
            self._cache.move_to_end(path)
            return wave
        wave = load_wave(path)
        if self._cache_size > 0:
            self._cache[path] = wave
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return wave

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, (a, b, _, _, tone) = self.items[i]
        wave = self._load(path)
        if b > wave.numel():
            raise ValueError(f"Syllable extends beyond the resampled audio: {path}")
        return resized_syllables(wave, [(a, b)])[0], tone - 1


def fit_tone(args, clips, spans):
    training = ToneExamples(clips, spans, args.language, args.split)
    if not training:
        raise ValueError(f"No syllables for {args.language}/{args.split}.")
    model = ToneModel(TONE_SIZE[args.language]).to(args.device)
    counts = torch.bincount(torch.tensor([s[-1] - 1 for _, s in training.items]),
                            minlength=TONE_SIZE[args.language]).float()
    weights = counts.clamp_min(1).rsqrt().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    pin = args.device.startswith("cuda")
    loader = DataLoader(training, batch_size=args.batch, shuffle=True,
                        num_workers=args.workers, pin_memory=pin,
                        persistent_workers=(args.workers > 0))
    for epoch in range(args.epochs):
        total_loss = 0.0
        steps = 0
        for wave, labels in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(wave.to(args.device, non_blocking=pin)),
                                   labels.to(args.device, non_blocking=pin), weight=weights)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        print(f"tone {args.language}/{args.split} epoch={epoch + 1}/{args.epochs} "
              f"loss={total_loss / max(1, steps):.4f}", flush=True)
    return {"model": model.state_dict(), "language": args.language, "split": args.split}


def _crop_worker_init(worker_id):
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "seed"):
        info.dataset.random = random.Random(info.dataset.seed + 1009 * (worker_id + 1))


class Crops(Dataset):
    def __init__(self, clips, spans, seed):
        self.items = [c for c in clips if c["split"] in {"teacher", "scorer"}]
        self.spans = spans
        self.seed = seed
        self.random = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        clip = self.items[i]
        wave = load_wave(clip["wav"])
        if wave.numel() == 0:
            raise ValueError(f"Empty waveform: {clip['clip_id']}")
        start = self.random.randint(0, max(0, wave.numel() - CROP))
        visible = [(a - start, b - start, u - start, v - start)
                   for a, b, u, v, _ in self.spans[clip["clip_id"]]
                   if start <= a < b <= min(start + CROP, wave.numel())]
        return fixed_length(wave[start:start + CROP], CROP), clip["language"], visible


class VoicedLosses(nn.Module):
    def __init__(self, teachers, device, *, need_tone=True, need_pitch=True):
        super().__init__()
        self.device = device
        self.crepe = None
        self.teachers = nn.ModuleDict()
        if need_tone:
            for language, path in teachers.items():
                checkpoint = torch.load(path, map_location=device, weights_only=True)
                if checkpoint["language"] != language or checkpoint["split"] != "teacher":
                    raise ValueError(f"Expected a teacher checkpoint for {language}.")
                model = ToneModel(TONE_SIZE[language]).to(device)
                model.load_state_dict(checkpoint["model"])
                self.teachers[language] = model.eval().requires_grad_(False)
        if need_pitch:
            import torchcrepe

            self.crepe = torchcrepe
            self.crepe.load.model(device, "tiny")
            self.crepe.infer.model.eval().requires_grad_(False)
        self.register_buffer("cents", torch.arange(360, device=device) * 20.0 + 1997.379408437619)
        self.register_buffer("window", torch.hann_window(1024, device=device))

    def activations(self, waves, *, use_bf16=False):
        frames = F.pad(waves.float(), (512, 512)).unfold(-1, 1024, HOP)
        frames = frames - frames.mean(dim=-1, keepdim=True)
        frames = frames / frames.std(dim=-1, correction=0, keepdim=True).clamp_min(1e-6)
        batch, number, _ = frames.shape
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            scores = self.crepe.infer(frames.reshape(-1, 1024), model="tiny", device=self.device)
        return scores.float().reshape(batch, number, -1)

    def forward(self, clean, marked, metadata, weights, *, use_bf16=False):
        zero = marked.sum() * 0
        pitch = band = tone = zero
        if weights["f0"] or weights["band"]:
            hz = 10 * torch.exp2(self.cents / 1200)
            valid = (hz >= 50) & (hz <= 500)
            with torch.no_grad():
                clean_scores = self.activations(clean, use_bf16=use_bf16).masked_fill(~valid, 0)
                confidence, peak = clean_scores.max(dim=-1)
                times = torch.arange(clean_scores.shape[1], device=clean.device) * HOP
                voiced = torch.zeros_like(confidence, dtype=torch.bool)
                for i, (_, spans) in enumerate(metadata):
                    for _, _, u, v in spans:
                        voiced[i] |= (times >= u) & (times < v)
                voiced &= confidence >= 0.30
            if voiced.any() and weights["f0"]:
                bin_ids = torch.arange(360, device=clean.device)
                preselected = (bin_ids - peak[..., None]).abs() <= 4
                selected = preselected & valid

                def soft_cents(scores):
                    mass = scores.float() * selected
                    return (mass * self.cents).sum(-1) / mass.sum(-1).clamp_min(1e-8)

                pitch = (soft_cents(self.activations(marked, use_bf16=use_bf16))[voiced]
                         - soft_cents(clean_scores)[voiced]).abs().mean() / 100
            if voiced.any() and weights["band"]:
                center = hz[peak]
                bins = torch.fft.rfftfreq(1024, device=marked.device, d=1 / RATE)
                width = torch.maximum(torch.full_like(center, 25), center * .10)
                distance = (bins - center[..., None]).abs() - width[..., None]
                ramp = (distance / 25).clamp(0, 1) * torch.pi
                mask = voiced[..., None] * (1 + torch.cos(ramp)) / 2

                def power(x):
                    return torch.stft(x.float(), n_fft=1024, hop_length=HOP,
                                      window=self.window, return_complex=True).abs().square().transpose(1, 2)

                band = (mask * power(marked - clean)).sum() / (1e-8 + (mask * power(clean)).sum())
        if weights["tone"]:
            divergences = []
            for i, (language, spans) in enumerate(metadata):
                if spans:
                    intervals = [(a, b) for a, b, _, _ in spans]
                    teacher = self.teachers[language]
                    with torch.no_grad():
                        reference = teacher(resized_syllables(clean[i], intervals)).softmax(dim=-1)
                    comparison = teacher(resized_syllables(marked[i], intervals)).log_softmax(dim=-1)
                    divergences.append(F.kl_div(comparison, reference, reduction="none").sum(-1))
            if divergences:
                tone = torch.cat(divergences).mean()
        return pitch, tone, band


def _apply_pair(clean_t, encoded_t, channel, severity, settings):
    with torch.no_grad():
        if channel == "identity":
            return clean_t, encoded_t
        if channel == "pitch":
            try:
                key = (float(severity), str(clean_t.device), clean_t.dtype)
                ps = _TRAIN_PITCH_CACHE.get(key)
                if ps is None:
                    ps = AT.PitchShift(RATE, float(severity))
                    _ = ps(torch.zeros(1, 1600, dtype=clean_t.dtype))
                    ps.requires_grad_(False)
                    ps = ps.to(device=clean_t.device).eval()
                    _TRAIN_PITCH_CACHE[key] = ps
                both = fixed_length(ps(torch.stack([clean_t, encoded_t])), clean_t.numel())
                return both[0], both[1]
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                both = fixed_length(AF.pitch_shift(torch.stack([clean_t.cpu(), encoded_t.cpu()]), RATE, severity),
                                    clean_t.numel()).to(clean_t.device)
                return both[0], both[1]
        if channel == "resampling":
            rate = int(severity)
            both = torch.stack([clean_t, encoded_t])
            both = fixed_length(AF.resample(AF.resample(both, RATE, rate), rate, RATE), clean_t.numel())
            return both[0], both[1]
        return (apply_channel(clean_t, channel, severity, settings),
                apply_channel(encoded_t, channel, severity, settings))


def _ms_stft_loss(clean, marked, windows):
    total = 0.0
    for n_fft, win in windows:
        s1 = torch.stft(clean, n_fft, n_fft // 4, window=win, return_complex=True).abs()
        s2 = torch.stft(marked, n_fft, n_fft // 4, window=win, return_complex=True).abs()
        sc = (s1 - s2).norm(p="fro", dim=(-2, -1)) / (s1.norm(p="fro", dim=(-2, -1)) + 1e-8)
        lm = F.l1_loss(torch.log(s1 + 1e-5), torch.log(s2 + 1e-5))
        total = total + sc.mean() + lm
    return total / len(windows)


def train_step(adapter, tone_losses, batch, settings, variant_weights, channel_rng, payload_rng,
               executor=None, use_bf16=False, stft_windows=None):
    wave = torch.stack([item[0] for item in batch]).to(adapter.device)
    metadata = [(item[1], item[2]) for item in batch]
    message = torch.randint(0, 2, (wave.shape[0], adapter.bits),
                            device=adapter.device, generator=payload_rng)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        marked = adapter.generator(wave[:, None], sample_rate=RATE, message=message)[:, 0].clamp(-1, 1)
    marked_f32 = marked.float()
    pitch, tone, band = tone_losses(wave, marked_f32, metadata, variant_weights, use_bf16=use_bf16)

    channel_names = list(settings["train_channels"])
    probs_map = settings.get("channel_probs")
    if probs_map and len(channel_names) > 1:
        ch_weights = [float(probs_map.get(c, 1.0)) for c in channel_names]
        chosen_chs = channel_rng.choices(channel_names, weights=ch_weights, k=wave.shape[0])
    else:
        chosen_chs = [channel_rng.choice(channel_names) for _ in range(wave.shape[0])]
    draws = [(ch, channel_rng.choice(settings["train_channels"][ch])) for ch in chosen_chs]

    # Dispatch CPU-bound codec/VC channels to threads while GPU-native pitch/resampling run on device
    cpu_channels = {"mp3", "opus", "voice_conversion"}
    futures = {}
    pairs = [None] * wave.shape[0]
    for i, (ch, sev) in enumerate(draws):
        if ch == "identity":
            pairs[i] = (wave[i].detach(), marked_f32[i].detach())
        elif ch in cpu_channels and executor is not None:
            futures[i] = executor.submit(
                _apply_pair, wave[i].detach().cpu(), marked_f32[i].detach().cpu(), ch, sev, settings
            )
    for i, (ch, sev) in enumerate(draws):
        if pairs[i] is None and i not in futures:
            pairs[i] = _apply_pair(wave[i].detach(), marked_f32[i].detach(), ch, sev, settings)
    for i, fut in futures.items():
        neg_cpu, tr_cpu = fut.result()
        pairs[i] = (neg_cpu.to(adapter.device), tr_cpu.to(adapter.device))

    neg_batch = torch.stack([neg for neg, _ in pairs])
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        neg_scores, _ = adapter.detector(neg_batch[:, None], sample_rate=RATE)
    neg_scores = neg_scores.float().clamp(1e-6, 1 - 1e-6)
    clean_losses = [
        F.binary_cross_entropy(neg_scores[i : i + 1, 1], torch.zeros_like(neg_scores[i : i + 1, 1]))
        for i in range(wave.shape[0])
    ]

    pos_signals = []
    pos_meta = []
    for i, (encoded, (channel, _), (_, transformed)) in enumerate(zip(marked_f32, draws, pairs, strict=True)):
        if channel == "voice_conversion":
            pos_signals.append(transformed)
            pos_meta.append((i, True))
            pos_signals.append(encoded)
            pos_meta.append((i, False))
        elif channel == "identity":
            pos_signals.append(encoded)
            pos_meta.append((i, False))
        else:
            pos_signals.append(encoded + (transformed - encoded.detach()))
            pos_meta.append((i, False))

    pos_batch = torch.stack(pos_signals)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        pos_probs, pos_bits = adapter.detector(pos_batch[:, None], sample_rate=RATE)
    pos_probs = pos_probs.float().clamp(1e-6, 1 - 1e-6)
    pos_bits = pos_bits.float().clamp(1e-6, 1 - 1e-6)

    positive_losses = []
    for k, (item_idx, is_vc_transformed) in enumerate(pos_meta):
        p = pos_probs[k : k + 1]
        b = pos_bits[k : k + 1]
        recover = F.binary_cross_entropy(b, message[item_idx].float()[None])
        presence = p[:, 1].mean(-1) if is_vc_transformed else p[:, 1]
        detection = F.binary_cross_entropy(presence, torch.ones_like(presence))
        positive_losses.append(detection + recover + clean_losses[item_idx])

    watermark = torch.stack(positive_losses).mean()
    diff = marked_f32 - wave
    l1 = diff.abs().mean()
    if settings.get("perceptual_fidelity") and stft_windows is not None:
        stft_l = _ms_stft_loss(wave, marked_f32, stft_windows)
        rms_sig = wave.pow(2).mean(dim=-1).sqrt()
        rms_err = diff.pow(2).mean(dim=-1).sqrt()
        snr_db = 20.0 * torch.log10((rms_sig + 1e-8) / (rms_err + 1e-8))
        snr_pen = F.relu(float(settings.get("target_snr_db", 24.0)) - snr_db).mean()
        residual = 15.0 * l1 + 4.0 * stft_l + 0.5 * snr_pen
    else:
        residual = l1
    return (watermark + variant_weights["residual"] * residual + variant_weights["f0"] * pitch
            + variant_weights["tone"] * tone + variant_weights["band"] * band)


def _atomic_save(state, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fit_watermark(args, clips, spans):
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    if settings.get("max_steps"):
        args.steps = min(args.steps, int(settings["max_steps"]))
    if settings.get("lr"):
        args.lr = float(settings["lr"])
    weights = {"residual": 0.2, "f0": 0.3, "tone": 0.3, "band": 0.3}
    weights.update(settings.get("weights", {}))
    for component in ("f0", "tone", "band", "residual"):
        if args.variant == "drop_" + component or (args.variant == "drop_all_tone" and component != "residual"):
            weights[component] = 0
    if args.variant == "drop_augmentation":
        settings["train_channels"] = {"identity": [0]}
    if weights["tone"] and set(settings["teachers"]) != set(TONE_SIZE):
        raise ValueError("Register a Vietnamese and a Mandarin teacher checkpoint.")
    adapter = AudioSealAdapter(settings, args.device)
    adapter.generator.train()
    adapter.detector.train()
    tone_losses = VoicedLosses(
        settings["teachers"], args.device,
        need_tone=bool(weights["tone"]),
        need_pitch=bool(weights["f0"] or weights["band"]),
    )
    stft_windows = (
        [(n, torch.hann_window(n, device=args.device)) for n in (256, 512, 1024)]
        if settings.get("perceptual_fidelity") else None
    )
    use_bf16 = (not args.no_bf16) and args.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()
    print(f"Training watermark variant={args.variant} seed={args.seed} steps={args.steps} lr={args.lr} bf16={use_bf16}", flush=True)
    params = list(adapter.generator.parameters()) + list(adapter.detector.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=float(settings.get("weight_decay", 0.01)))
    data = Crops(clips, spans, args.seed)
    if not data:
        raise ValueError("Watermark training has no clips.")
    shuffle_rng = torch.Generator().manual_seed(args.seed + 1)
    channel_rng = random.Random(args.seed + 2)
    payload_rng = torch.Generator(device=args.device).manual_seed(args.seed + 3)

    ckpt_path = args.out.with_suffix(".ckpt.pt")
    start_step = 0
    prior_wall = 0.0
    if args.resume and ckpt_path.is_file():
        saved = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        adapter.generator.load_state_dict(saved["generator"])
        adapter.detector.load_state_dict(saved["detector"])
        opt.load_state_dict(saved["optimizer"])
        start_step = int(saved["step"])
        prior_wall = float(saved.get("wall_seconds", 0.0))
        if "channel_rng" in saved:
            channel_rng.setstate(saved["channel_rng"])
        if "shuffle_rng" in saved:
            shuffle_rng.set_state(saved["shuffle_rng"].cpu())
        if "payload_rng" in saved:
            payload_rng.set_state(saved["payload_rng"].to(args.device))
        print(f"Resumed {args.variant} seed={args.seed} from step {start_step}/{args.steps}", flush=True)

    started = time.perf_counter()
    batches = DataLoader(data, batch_size=args.batch, shuffle=True, collate_fn=list,
                         generator=shuffle_rng, num_workers=args.workers,
                         worker_init_fn=_crop_worker_init if args.workers > 0 else None,
                         persistent_workers=(args.workers > 0))
    iterator = iter(batches)
    executor = ThreadPoolExecutor(max_workers=args.aug_workers) if args.aug_workers > 1 else None
    try:
        use_cosine = bool(settings.get("cosine_lr", False))
        for step in range(start_step, args.steps):
            if use_cosine:
                frac = step / max(args.steps - 1, 1)
                cur_lr = args.lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            acc_loss = 0.0
            for _ in range(args.accumulate):
                batch = next(iterator, None)
                if batch is None:
                    iterator = iter(batches)
                    batch = next(iterator)
                loss = train_step(adapter, tone_losses, batch, settings, weights, channel_rng,
                                  payload_rng, executor=executor, use_bf16=use_bf16,
                                  stft_windows=stft_windows) / args.accumulate
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at step {step}")
                loss.backward()
                acc_loss += float(loss.item())
            if settings.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(params, float(settings["grad_clip"]))
            opt.step()
            done = step + 1
            if args.log_every and done % args.log_every == 0:
                elapsed = time.perf_counter() - started
                rate = (done - start_step) / max(elapsed, 1e-6)
                eta_h = (args.steps - done) / max(rate, 1e-6) / 3600
                print(f"step={done}/{args.steps} loss={acc_loss:.5f} "
                      f"steps_per_s={rate:.2f} eta_h={eta_h:.2f}", flush=True)
            if args.save_every and done < args.steps and done % args.save_every == 0:
                _atomic_save({
                    "generator": adapter.generator.state_dict(),
                    "detector": adapter.detector.state_dict(),
                    "optimizer": opt.state_dict(),
                    "step": done,
                    "wall_seconds": prior_wall + (time.perf_counter() - started),
                    "seed": args.seed,
                    "variant": args.variant,
                    "weights": weights,
                    "channel_rng": channel_rng.getstate(),
                    "shuffle_rng": shuffle_rng.get_state().cpu(),
                    "payload_rng": payload_rng.get_state().cpu(),
                }, ckpt_path)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    result = {"generator": adapter.generator.state_dict(), "detector": adapter.detector.state_dict(),
              "seed": args.seed, "variant": args.variant, "steps": args.steps, "weights": weights,
              "wall_seconds": prior_wall + (time.perf_counter() - started),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None}
    if ckpt_path.is_file():
        ckpt_path.unlink()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--workers", type=int, default=(0 if os.name == "nt" else 4))
    actions = parser.add_subparsers(dest="kind", required=True)
    tone = actions.add_parser("tone")
    tone.add_argument("--language", choices=TONE_SIZE, required=True)
    tone.add_argument("--split", choices=("teacher", "scorer"), required=True)
    tone.add_argument("--epochs", type=int, default=12)
    watermark = actions.add_parser("watermark")
    watermark.add_argument("--settings", required=True, type=Path)
    watermark.add_argument("--variant", choices=VARIANTS, default="full")
    watermark.add_argument("--steps", type=int, default=25000)
    watermark.add_argument("--accumulate", type=int, default=4)
    watermark.add_argument("--aug-workers", type=int, default=6)
    watermark.add_argument("--save-every", type=int, default=1000)
    watermark.add_argument("--log-every", type=int, default=100)
    watermark.add_argument("--resume", action="store_true")
    watermark.add_argument("--no-bf16", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    clips, spans = read_data(args.data)
    state = fit_tone(args, clips, spans) if args.kind == "tone" else fit_watermark(args, clips, spans)
    _atomic_save(state, args.out)


if __name__ == "__main__":
    main()
