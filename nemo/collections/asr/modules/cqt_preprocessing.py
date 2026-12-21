# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Constant-Q log-power spectrogram front end, frame-aligned with the mel front end.

Why: a mel filterbank spaces its bins on a perceptual scale and uses ONE short window (25 ms) for every frequency, so
low-frequency harmonics are smeared together. A constant-Q transform spaces bins geometrically (``bins_per_octave``
per octave) and uses a window that is long for low frequencies and short for high ones (window length ~ Q / f), so
harmonic structure and pitch are resolved at low frequency while high-frequency events stay sharp in time.

FRAME ALIGNMENT. The point of this module is to run next to ``AudioToMelSpectrogramPreprocessor``: for the same input
it returns the SAME number of frames and the SAME reported lengths, so two encoders downstream of the two front ends
produce outputs that line up one-to-one. Frame ``t`` is centred on sample ``t * hop`` (as for the mel front end with
``center=True``); the tensor has ``num_samples // hop + 1`` frames and the reported length is ``num_samples // hop``.

Implementation: each CQT bin is one complex Hann-windowed exponential of length ~Q*sr/f, applied as a strided 1-D
convolution (stride = hop). Bins are grouped by octave and each group uses only its own (octave-specific) kernel
length, which is ~3.5x cheaper than one convolution with the longest kernel for every bin.
"""
import math
from typing import List

import torch
import torch.nn.functional as F

from nemo.collections.asr.modules.audio_preprocessing import AudioPreprocessor
from nemo.collections.asr.parts.preprocessing.features import normalize_batch
from nemo.core.classes import Exportable, typecheck
from nemo.core.neural_types import AudioSignal, LengthsType, MelSpectrogramType, NeuralType

__all__ = ["ConstantQSpectrogramPreprocessor"]


class ConstantQSpectrogramPreprocessor(AudioPreprocessor, Exportable):
    """Log constant-Q power spectrogram.

    Args:
        sample_rate: input sample rate.
        window_stride: hop in seconds (0.01 to line up with the mel front end).
        fmin: centre frequency of the lowest bin, Hz.
        n_bins: total number of bins (``bins_per_octave`` per octave). ``fmin * 2**((n_bins-1)/bins_per_octave)`` must
            stay below Nyquist.
        bins_per_octave: bins per octave (24 = quarter-tone spacing).
        filter_scale: scales every window length (and so the frequency resolution); 1.0 is the textbook CQT.
        normalize: ``per_feature`` (per utterance, per bin), as for the mel front end; anything else disables it.
        log_zero_guard_value: added to the power before the log.
        pad_value: value written beyond each utterance's length.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        window_stride: float = 0.01,
        fmin: float = 62.5,
        n_bins: int = 168,
        bins_per_octave: int = 24,
        filter_scale: float = 1.0,
        normalize: str = "per_feature",
        log_zero_guard_value: float = 2**-24,
        pad_value: float = 0.0,
    ):
        hop = int(round(window_stride * sample_rate))
        super().__init__(win_length=hop, hop_length=hop)
        if n_bins % bins_per_octave:
            raise ValueError(f"n_bins={n_bins} must be a multiple of bins_per_octave={bins_per_octave}")
        fmax = fmin * 2 ** ((n_bins - 1) / bins_per_octave)
        if fmax >= sample_rate / 2:
            raise ValueError(f"top bin {fmax:.0f} Hz is at/above Nyquist {sample_rate / 2:.0f} Hz")
        self._sample_rate = sample_rate
        self.hop = hop
        self.fmin = fmin
        self.n_bins = n_bins
        self.bins_per_octave = bins_per_octave
        self.normalize = normalize
        self.log_zero_guard_value = log_zero_guard_value
        self.pad_value = pad_value

        q = filter_scale / (2 ** (1.0 / bins_per_octave) - 1.0)
        self.group_lengths: List[int] = []
        for g in range(n_bins // bins_per_octave):
            kernels, lens = [], []
            for b in range(bins_per_octave):
                f = fmin * 2 ** ((g * bins_per_octave + b) / bins_per_octave)
                lens.append(int(math.ceil(q * sample_rate / f)))
            length = max(lens) | 1  # odd, so the kernel has a centre sample
            re = torch.zeros(bins_per_octave, 1, length)
            im = torch.zeros(bins_per_octave, 1, length)
            for b, n_k in enumerate(lens):
                f = fmin * 2 ** ((g * bins_per_octave + b) / bins_per_octave)
                n_k = n_k | 1
                n = torch.arange(n_k, dtype=torch.float64) - n_k // 2
                win = torch.hann_window(n_k, periodic=False, dtype=torch.float64)
                win = win / win.sum()  # unit-DC-gain window: a tone's amplitude does not depend on the bin's length
                ph = 2 * math.pi * f * n / sample_rate
                lo = length // 2 - n_k // 2
                re[b, 0, lo : lo + n_k] = (win * torch.cos(ph)).float()
                im[b, 0, lo : lo + n_k] = (-win * torch.sin(ph)).float()
            # Not persistent: deterministic from the config, so they must not bloat checkpoints or fail on resume.
            self.register_buffer(f"w_{g}", torch.cat([re, im], dim=0), persistent=False)
            self.group_lengths.append(length)

    @property
    def input_types(self):
        return {
            "input_signal": NeuralType(("B", "T"), AudioSignal(freq=self._sample_rate)),
            "length": NeuralType(tuple("B"), LengthsType()),
        }

    @property
    def output_types(self):
        return {
            "processed_signal": NeuralType(("B", "D", "T"), MelSpectrogramType()),
            "processed_length": NeuralType(tuple("B"), LengthsType()),
        }

    def get_seq_len(self, seq_len: torch.Tensor) -> torch.Tensor:
        """Same rule as the mel front end (center=True): floor(samples / hop)."""
        return torch.floor_divide(seq_len, self.hop).to(torch.long)

    @typecheck()
    @torch.no_grad()
    def forward(self, input_signal, length):
        feats, out_len = self.get_features(input_signal.to(torch.float32), length)
        return feats.to(self.dtype_sentinel_tensor.dtype), out_len

    @torch.no_grad()
    def get_features(self, input_signal, length):
        x = input_signal.unsqueeze(1)
        power = []
        for g, L in enumerate(self.group_lengths):
            # pad so the frame count is T//hop + 1 with frame t centred on sample t*hop
            y = F.conv1d(F.pad(x, (L // 2, L // 2 + 1)), getattr(self, f"w_{g}"), stride=self.hop)
            re, im = y.chunk(2, dim=1)
            power.append(re * re + im * im)
        feats = torch.log(torch.cat(power, dim=1) + self.log_zero_guard_value)  # [B, n_bins, T//hop + 1]

        seq_len = self.get_seq_len(length)
        if self.normalize == "per_feature":
            feats, _, _ = normalize_batch(feats, seq_len, "per_feature")
        mask = torch.arange(feats.shape[-1], device=feats.device).unsqueeze(0) >= seq_len.unsqueeze(1)
        feats = feats.masked_fill(mask.unsqueeze(1), self.pad_value)
        return feats, seq_len
