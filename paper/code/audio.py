"""Local waveform IO, benchmark channels and released watermark adapters."""
from __future__ import annotations

import importlib
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
import torchaudio.transforms as AT

RATE = 16000
_PITCH_SHIFT_CACHE: dict[tuple[float, str, torch.dtype], AT.PitchShift] = {}


class Unavailable(RuntimeError):
    """A licensed checkpoint, runtime dependency or method adapter is missing."""


def load_wave(path):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = torch.from_numpy(samples.mean(axis=1))
    if rate != RATE:
        wave = AF.resample(wave, rate, RATE)
    return wave


def write_wave(path, wave):
    sf.write(path, wave.detach().cpu().numpy(), RATE, subtype="FLOAT")


def fixed_length(wave, length):
    return torch.nn.functional.pad(wave, (0, max(0, length - wave.size(-1))))[..., :length]


def roundtrip(wave, codec, kbps, ffmpeg):
    suffix = ".mp3" if codec == "mp3" else ".opus"
    encoder = "libmp3lame" if codec == "mp3" else "libopus"
    shm = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    with tempfile.TemporaryDirectory(prefix="tonesafe-codec-", dir=shm) as tmp:
        source = Path(tmp) / "clean.wav"
        encoded = source.with_suffix(suffix)
        decoded = Path(tmp) / "decoded.wav"
        write_wave(source, wave)
        common = [ffmpeg, "-v", "error", "-nostdin", "-y", "-threads", "1"]
        subprocess.run([*common, "-i", str(source), "-ac", "1", "-c:a", encoder,
                        "-b:a", f"{kbps}k", str(encoded)], check=True)
        subprocess.run([*common, "-i", str(encoded), "-ar", str(RATE), "-ac", "1",
                        "-c:a", "pcm_f32le", str(decoded)], check=True)
        result = load_wave(decoded)
    if abs(result.numel() - wave.numel()) > RATE // 100:
        raise ValueError("Codec changed duration by more than 10 ms.")
    return fixed_length(result, wave.numel()).to(wave.device)


def waveform_pitch_shift(wave, steps):
    key = (float(steps), str(wave.device), wave.dtype)
    ps = _PITCH_SHIFT_CACHE.get(key)
    if ps is None:
        with torch.inference_mode(False), torch.no_grad():
            ps = AT.PitchShift(RATE, float(steps))
            _ = ps(torch.zeros(1, 1600, dtype=wave.dtype))
            ps.requires_grad_(False)
            ps = ps.to(device=wave.device).eval()
        _PITCH_SHIFT_CACHE[key] = ps
    return fixed_length(ps(wave.unsqueeze(0)).squeeze(0), wave.numel())


def apply_channel(wave, name, severity, settings, *, spans=None):
    if name == "identity" or (name.startswith("adaptive_") and severity == 0):
        return wave
    if name in {"mp3", "opus"}:
        return roundtrip(wave, name, int(severity), settings.get("ffmpeg", "ffmpeg"))
    if name == "resampling":
        rate = int(severity)
        return fixed_length(AF.resample(AF.resample(wave, RATE, rate), rate, RATE), wave.numel())
    if name in {"pitch", "adaptive_global"}:
        return waveform_pitch_shift(wave, severity)
    if name in {"voice_conversion", "adaptive_target", "adaptive_control"}:
        adapter_key = "voice_conversion" if name == "voice_conversion" else "adaptive_pitch"
        plugin = settings.get(adapter_key)
        if not plugin:
            raise Unavailable(f"Register a local {adapter_key} audio adapter for {name}.")
        return importlib.import_module(plugin).transform(wave, RATE, name, severity)
    raise ValueError(f"Unknown audio channel: {name}")


class AudioSealAdapter:
    bits = 16

    def __init__(self, settings, device, *, fine_tuned=False):
        if importlib.util.find_spec("triton") is None:
            os.environ.setdefault("NO_TORCH_COMPILE", "1")
        from audioseal import AudioSeal

        self.device = device
        self.alpha = float(settings.get("strength", 1.0))
        self.generator = AudioSeal.load_generator(settings.get("generator", "audioseal_wm_16bits")).to(device)
        self.detector = AudioSeal.load_detector(settings.get("detector", "audioseal_detector_16bits")).to(device)
        if fine_tuned:
            checkpoint = settings.get("checkpoint")
            if not checkpoint:
                raise Unavailable("Set the ToneSafe checkpoint for this seed and ablation.")
            state = torch.load(checkpoint, map_location=device, weights_only=True)
            self.generator.load_state_dict(state["generator"])
            self.detector.load_state_dict(state["detector"])
        self.generator.eval()
        self.detector.eval()

    def embed(self, wave, payload):
        x = wave[None, None, :].to(self.device)
        b = torch.tensor(payload, device=self.device).long()[None, :]
        use_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            marked = self.generator(x, sample_rate=RATE, message=b, alpha=self.alpha)
        return marked[0, 0].float().clamp(-1, 1).cpu()

    def decode(self, wave):
        use_bf16 = str(self.device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            probability, bits = self.detector(wave[None, None, :].to(self.device), sample_rate=RATE)
        return float(probability[:, 1].float().mean().cpu()), (bits.float().flatten().cpu() >= .5).int().tolist()


class WavMarkAdapter:
    bits = 16

    def __init__(self, settings, device):
        import wavmark
        from wavmark.utils import wm_add_util

        self.api = wavmark
        self.device = device
        self.start_bit = wm_add_util.fix_pattern[0:16]
        self.model = wavmark.load_model().to(device).eval()

    def embed(self, wave, payload):
        marked, _ = self.api.encode_watermark(self.model, wave.numpy(),
                                               np.asarray(payload, dtype=np.float32),
                                               show_progress=False)
        return torch.as_tensor(marked, dtype=torch.float32).clamp(-1, 1)

    def decode(self, wave):
        arr = wave.numpy()
        pts = []
        chunk = 17600
        max_chunks = min(3, max(1, (len(arr) - 16000) // chunk + 1))
        for i in range(max_chunks):
            for off in (0, 800):
                p = i * chunk + off
                if p + 16000 <= len(arr):
                    pts.append(p)
        if not pts:
            return 0.0, []
        batch = np.array([arr[p:p + 16000] for p in pts], dtype=np.float32)
        with torch.no_grad():
            sig = torch.from_numpy(batch).to(self.device)
            decoded = (self.model.decode(sig) >= 0.5).int().detach().cpu().numpy()
        hits = [b[16:] for b in decoded if np.array_equal(b[:16], self.start_bit)]
        if not hits:
            return 0.0, []
        mean_payload = (np.array(hits).mean(axis=0) >= 0.5).astype(int).tolist()
        return 1.0, mean_payload


class NoOpAdapter:
    bits = 0

    def embed(self, wave, payload):
        return wave.clone()

    def decode(self, wave):
        return None, []


def method_adapter(method, settings, device):
    if method in {"AudioSeal", "ToneSafe"}:
        return AudioSealAdapter(settings, device, fine_tuned=(method == "ToneSafe"))
    if method == "WavMark":
        return WavMarkAdapter(settings, device)
    if method == "No-op":
        return NoOpAdapter()
    module = settings.get("adapter")
    if module:
        return importlib.import_module(module).Adapter(settings, device)
    raise Unavailable(f"Register a validated local adapter and checkpoint for {method}.")
