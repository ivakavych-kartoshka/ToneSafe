"""Local, detector-independent pitch stress conditions for registered test recordings."""
from __future__ import annotations

import torch
import torchcrepe

from audio import RATE, waveform_pitch_shift


@torch.inference_mode()
def transform(wave, sample_rate, name, severity):
    if sample_rate != RATE or name not in {"adaptive_target", "adaptive_control"}:
        raise ValueError("Expected a registered 16 kHz nucleus stress condition.")
    if abs(severity) not in {1, 2, 3}:
        raise ValueError("Registered shifts are one to three semitones in either direction.")

    original_device = wave.device
    crepe_device = original_device if original_device.type == "cuda" else (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    wave = wave.cpu().float()
    n_fft, hop = 1024, 160
    pitch, confidence = torchcrepe.predict(wave[None], sample_rate, hop,
                                          fmin=50, fmax=500, model="tiny",
                                          batch_size=512, device=crepe_device, return_periodicity=True)
    pitch, confidence = pitch[0].cpu(), confidence[0].cpu()
    reference = torch.nan_to_num(pitch, nan=0.0)
    voiced = torch.isfinite(pitch) & (confidence >= .30)
    width = (reference * .10).clamp_min(25)
    bins = torch.fft.rfftfreq(n_fft, d=1 / sample_rate)
    if name == "adaptive_control":
        # Offset the same-width window beyond the protected band's tapered edge.
        reference = reference + 2 * (width + 25)
    margin = (bins[:, None] - reference).abs() - width
    mask = voiced * (1 + torch.cos(torch.pi * (margin / 25).clamp(0, 1))) / 2
    window = torch.hann_window(n_fft)
    spectrum = torch.stft(wave, n_fft, hop_length=hop, window=window, return_complex=True)
    if spectrum.shape != mask.shape:
        raise ValueError("Pitch and STFT frames must use the same time grid.")
    selected = torch.istft(spectrum * mask, n_fft, hop_length=hop, window=window, length=wave.numel())
    shifted = waveform_pitch_shift(selected.to(crepe_device), severity).cpu()
    return (wave + shifted - selected).clamp(-1, 1).to(original_device)
