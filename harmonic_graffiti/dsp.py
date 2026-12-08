"""Renderer adapted from ACIDS-IRCAM/ddsp_pytorch (Apache-2.0).

Modified: linear control interpolation, explicit random generators, hard Nyquist
mask, circular noise-block convolution preserving wrapped FIR taps, CPU-only
offline interface, and separated harmonic/noise outputs.
See third_party/ddsp_pytorch/LICENSE and THIRD_PARTY.md.
"""

import math

import numpy as np
import torch
from scipy import signal
from scipy.io import wavfile

SR = 16000
HOP = 256
FRAMES = 64
N = HOP * FRAMES
HARMONICS = 64
BANDS = 32
NFFT = 1024
CENTERS = (np.arange(FRAMES) + 0.5) * HOP


def read_note(path):
    rate, audio = wavfile.read(path)
    if audio.dtype == np.uint8:
        audio = (audio.astype(float) - 128) / 128
    elif np.issubdtype(audio.dtype, np.signedinteger):
        audio = audio.astype(float) / abs(float(np.iinfo(audio.dtype).min))
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    divisor = math.gcd(rate, SR)
    audio = signal.resample_poly(audio, SR // divisor, rate // divisor)
    if len(audio) > N:
        raise ValueError("Supply a single note of at most 1.024 seconds.")
    return audio, np.pad(audio, (0, N - len(audio)))


def harmonic_synth(pitch, amplitudes, sampling_rate):
    omega = torch.cumsum(2 * math.pi * pitch / sampling_rate, 1)
    omegas = omega * torch.arange(1, amplitudes.shape[-1] + 1).to(omega)
    return (torch.sin(omegas) * amplitudes).sum(-1)


def amp_to_impulse_response(amp, target_size):
    impulse = torch.fft.irfft(amp.to(torch.complex64))
    filter_size = impulse.shape[-1]
    impulse = torch.roll(impulse, filter_size // 2, -1)
    impulse = impulse * torch.hann_window(filter_size, dtype=amp.dtype)
    impulse = torch.nn.functional.pad(impulse, (0, target_size - filter_size))
    return torch.roll(impulse, -filter_size // 2, -1)


def fft_convolve(signal, kernel):
    return torch.fft.irfft(torch.fft.rfft(signal) * torch.fft.rfft(kernel), n=signal.shape[-1])


@torch.no_grad()
def render(params, f0, seed, components=False):
    params = np.maximum(np.asarray(params, dtype=np.float32), 0)
    valid = np.arange(1, HARMONICS + 1) * f0 < SR / 2
    amps = params[:, :HARMONICS] * valid
    samples = np.arange(N)
    amp_samples = np.stack([np.interp(samples, CENTERS, a) for a in amps.T], -1)
    pitch = torch.full((1, N, 1), float(f0))
    harmonic = harmonic_synth(pitch, torch.from_numpy(amp_samples.astype(np.float32))[None], SR)[0]
    impulse = amp_to_impulse_response(torch.from_numpy(params[:, HARMONICS:].copy()), HOP)
    rng = torch.Generator().manual_seed(int(seed))
    white = torch.rand((FRAMES, HOP), generator=rng) * 2 - 1
    noise = fft_convolve(white, impulse).reshape(-1)
    h, n = harmonic.numpy(), noise.numpy()
    return (h, n) if components else h + n


def stft(y, nfft=NFFT, hop=HOP):
    padded = np.pad(y, (nfft // 2 - HOP // 2, nfft // 2 - HOP // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, nfft)[::hop]
    return np.fft.rfft(frames * signal.windows.hann(nfft, sym=False), axis=-1)


def features(y, f0):
    spec = np.abs(stft(y)).astype(np.float32)
    rms = np.sqrt(np.mean(y.reshape(FRAMES, HOP) ** 2, axis=1))
    return np.concatenate([np.log1p(spec), np.full((FRAMES, 1), np.log2(f0 / 440)),
                           np.log(rms[:, None] + 1e-5)], axis=1).astype(np.float32)


def spectral_error(reference, estimate):
    errors = []
    for size in (256, 512, 1024):
        a, b = np.abs(stft(reference, size)), np.abs(stft(estimate, size))
        errors.append(np.mean(np.abs(np.log(a + 1e-3) - np.log(b + 1e-3))))
    return float(np.mean(errors))


def baseline(y, f0, smoothing=1):
    magnitude = np.abs(stft(y))
    bins = np.arange(NFFT // 2 + 1)
    harmonic_bins = np.arange(1, HARMONICS + 1) * f0 * NFFT / SR
    valid = harmonic_bins < NFFT / 2
    amps = np.zeros((FRAMES, HARMONICS))
    window = signal.windows.hann(NFFT, sym=False)
    for k in np.flatnonzero(valid):
        nearest = int(round(harmonic_bins[k]))
        offset = harmonic_bins[k] - nearest
        response = abs(np.sum(window * np.exp(2j * np.pi * offset * np.arange(NFFT) / NFFT))) / 2
        amps[:, k] = magnitude[:, nearest] / max(response, 1e-8)
    distance = np.min(abs(bins[:, None] - harmonic_bins[valid][None]), axis=1)
    clean = (distance > 1.5) & (bins > 0) & (bins < NFFT / 2)
    centers = np.linspace(0, NFFT / 2, BANDS)
    gains = np.full((FRAMES, BANDS), np.nan)
    # Rayleigh median of STFT magnitude, corrected for uniform(-1, 1) noise.
    calibration = np.sqrt(3 / (np.sum(window ** 2) * np.log(2)))
    for j, center in enumerate(centers):
        selected = clean & (abs(bins - center) <= (NFFT / 2) / (BANDS - 1))
        if np.any(selected):
            gains[:, j] = np.median(magnitude[:, selected], axis=1) * calibration
    for row in gains:
        known = np.isfinite(row)
        row[:] = np.interp(centers, centers[known], row[known]) if np.any(known) else 0
    params = np.concatenate([amps, gains], axis=1)
    if smoothing > 1:
        from scipy.ndimage import uniform_filter1d
        params = uniform_filter1d(params, smoothing, axis=0, mode="nearest")
    params[:, :HARMONICS] *= valid
    return params.astype(np.float32)


def edit(params, hollow=0.0, erode=0.0):
    result = params.copy()
    before = np.sum(result[:, :HARMONICS] ** 2, axis=1, keepdims=True)
    result[:, 1:HARMONICS:2] *= 1 - hollow
    after = np.sum(result[:, :HARMONICS] ** 2, axis=1, keepdims=True)
    result[:, :HARMONICS] *= np.sqrt(before / np.maximum(after, 1e-12))
    result[:, :HARMONICS] *= np.sqrt(1 - erode)
    # White uniform noise has variance 1/3; sinusoids have mean square A^2/2.
    result[:, HARMONICS:] = np.sqrt(result[:, HARMONICS:] ** 2 + 1.5 * erode * before)
    return result
