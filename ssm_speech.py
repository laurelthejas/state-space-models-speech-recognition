"""State space models for speech: the code shared by both notebooks and the Streamlit app.

Two kinds of SSM layer, both written from the papers' equations in plain PyTorch, so they run on a Colab T4 GPU
or on a CPU:
- S4D, from "On the Parameterization and Initialization of Diagonal State Space Models" (Gu, Gupta, Goel and Ré,
  2022): fixed dynamics per channel, computed as one long convolution.
- A Mamba-2-style SSM (multi-head and selective), written from scratch following "Transformers are SSMs: Generalized Models and Efficient
  Algorithms Through Structured State Space Duality" (Dao and Gu, 2024): heads whose state updates depend on the
  input, computed with the chunked state space duality (SSD) algorithm.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SAMPLE_RATE = 16000
N_FFT, HOP = 400, 160          # 25 ms windows every 10 ms


# ----------------------------------------------------------------------------------------------- audio features
def mel_filterbank(n_mels, n_fft=N_FFT, sample_rate=SAMPLE_RATE, f_min=20.0, f_max=7600.0):
    """Triangular filters spaced evenly on the mel scale, which follows how people hear pitch."""
    to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    edges = to_hz(np.linspace(to_mel(f_min), to_mel(f_max), n_mels + 2))
    bins = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    bank = np.zeros((n_mels, len(bins)), dtype=np.float32)
    for m in range(n_mels):
        left, centre, right = edges[m], edges[m + 1], edges[m + 2]
        rising = (bins - left) / (centre - left)
        falling = (right - bins) / (right - centre)
        bank[m] = np.clip(np.minimum(rising, falling), 0, None)
    return torch.from_numpy(bank)


class LogMel(nn.Module):
    """Waveform (batch x samples, values -1 to 1) -> log-mel spectrogram (batch x frames x n_mels).

    Each utterance is normalized to zero mean and unit variance per mel band, so the loudness of the
    recording and the microphone matter less."""

    def __init__(self, n_mels):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.register_buffer("bank", mel_filterbank(n_mels), persistent=False)

    def forward(self, wave, lengths=None):
        with torch.autocast(device_type=wave.device.type, enabled=False):          # spectrogram in full precision
            return self._forward(wave.float(), lengths)

    def _forward(self, wave, lengths):
        spec = torch.stft(wave, N_FFT, HOP, window=self.window, return_complex=True).abs() ** 2
        mel = torch.log(torch.einsum("mf,bft->btm", self.bank, spec) + 1e-6)
        frames = mel.shape[1]
        if lengths is None:
            mask = torch.ones(mel.shape[:2], dtype=torch.bool, device=mel.device)
        else:
            mask = torch.arange(frames, device=mel.device)[None] < (lengths[:, None] // HOP + 1)
        m = mask[..., None].float()
        count = m.sum(1, keepdim=True).clamp_min(1)
        mean = (mel * m).sum(1, keepdim=True) / count
        std = (((mel - mean) ** 2 * m).sum(1, keepdim=True) / count).sqrt().clamp_min(1e-3)
        return (mel - mean) / std * m, mask


def resample(wave, rate_in, rate_out=SAMPLE_RATE):
    """Resamples a 1-D numpy waveform with a polyphase filter."""
    if rate_in == rate_out:
        return wave.astype(np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(rate_in, rate_out)
    return resample_poly(wave, rate_out // g, rate_in // g).astype(np.float32)


# ----------------------------------------------------------------------------------------------- the SSM layer
class S4D(nn.Module):
    """A diagonal state space layer. For each of the H channels it runs N/2 complex-valued states

        x'(t) = A x(t) + B u(t),    y(t) = Re(C x(t)) + D u(t),

    discretized with step dt, which turns the whole layer into one long convolution with kernel
    K[l] = 2 Re(sum_n C_n (exp(dt A_n) - 1) / A_n * exp(dt A_n l)). The convolution is computed with an FFT,
    so the cost grows as L log L in the sequence length L, and the kernel can be as long as the input."""

    def __init__(self, channels, state_size=64, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        h, n = channels, state_size // 2
        self.log_dt = nn.Parameter(torch.rand(h) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.C = nn.Parameter(torch.view_as_real(torch.randn(h, n, dtype=torch.cfloat) * 0.5 ** 0.5))
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(h, n)))          # S4D-Lin initialization
        self.A_imag = nn.Parameter(math.pi * torch.arange(n).float().repeat(h, 1))
        self.D = nn.Parameter(torch.randn(h))

    def kernel(self, length):
        dt = torch.exp(self.log_dt)[:, None]                                       # H x 1
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag                         # H x N, decaying states
        dtA = A * dt
        C = torch.view_as_complex(self.C) * (torch.exp(dtA) - 1.0) / A
        powers = torch.exp(dtA[..., None] * torch.arange(length, device=A.device))  # H x N x L
        return 2 * torch.einsum("hn,hnl->hl", C, powers).real

    def forward(self, u):                                                          # u: batch x H x L
        with torch.autocast(device_type=u.device.type, enabled=False):            # FFTs in full precision
            u = u.float()
            length = u.shape[-1]
            k = self.kernel(length)
            y = torch.fft.irfft(torch.fft.rfft(u, n=2 * length) * torch.fft.rfft(k, n=2 * length), n=2 * length)
            return y[..., :length] + u * self.D[:, None]


def segment_sum(x):
    """For x (..., T) returns S (..., T, T) with S[i, j] = x[j+1] + ... + x[i] for i >= j, and -inf above the
    diagonal, so exp(S) holds the decay between every pair of time steps (zero where j is after i)."""
    T = x.shape[-1]
    x = x[..., None].expand(*x.shape, T)                                           # [..., i, j] = x[i]
    below = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1)
    s = torch.cumsum(x.masked_fill(~below, 0), dim=-2)
    return s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device)), float("-inf"))


def ssd(x, a, b, c, chunk=32):
    """The chunked SSD algorithm of Mamba-2 for the multi-head recurrence

        h_t = exp(a_t) h_(t-1) + b_t x_t^T,    y_t = h_t c_t        (per head; h_t is P x N)

    x: batch x L x heads x P (already scaled by dt), a: batch x L x heads (dt * A, at most 0),
    b, c: batch x L x heads x N. Within each chunk the recurrence is evaluated as masked matrix products;
    between chunks, only the chunk-end states are carried over."""
    bsz, length, heads, p = x.shape
    pad = (-length) % chunk
    if pad:                                                                        # a = 0, x = 0: no change
        x, a, b, c = (F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (x, a, b, c))
    n_chunks = x.shape[1] // chunk
    x, b, c = (t.reshape(bsz, n_chunks, chunk, heads, -1) for t in (x, b, c))
    a = a.reshape(bsz, n_chunks, chunk, heads).permute(0, 3, 1, 2)                 # batch x heads x chunks x T
    a_cum = torch.cumsum(a, dim=-1)
    decay = torch.exp(segment_sum(a))                                              # within-chunk decays
    y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c, b, decay, x)
    to_end = torch.exp(a_cum[..., -1:] - a_cum)                                    # decay to the chunk end
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, to_end, x)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    chunk_decay = torch.exp(segment_sum(F.pad(a_cum[..., -1], (1, 0))))           # between chunk ends
    states = torch.einsum("bhzc,bchpn->bzhpn", chunk_decay, states)[:, :-1]        # state entering each chunk
    y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", c, states, torch.exp(a_cum))
    return (y_diag + y_off).reshape(bsz, n_chunks * chunk, heads, p)[:, :length]


class Mamba2Mixer(nn.Module):
    """The Mamba-2 mixer for one direction, in plain PyTorch (not the official CUDA package). The input is projected to a gate z, values x, and the
    selective parameters B, C and dt; x, B and C pass a short causal convolution; each of the heads then
    runs its own state space recurrence (decay A per head, B and C shared across heads) via SSD."""

    def __init__(self, dim, heads=8, state_size=32, expand=2, conv=4, chunk=32):
        super().__init__()
        inner = expand * dim
        assert inner % heads == 0
        self.heads, self.n, self.inner, self.chunk = heads, state_size, inner, chunk
        self.in_proj = nn.Linear(dim, 2 * inner + 2 * state_size + heads, bias=False)  # zero in, zero out
        conv_dim = inner + 2 * state_size
        self.conv = nn.Conv1d(conv_dim, conv_dim, conv, groups=conv_dim, padding=conv - 1)
        dt = torch.exp(torch.rand(heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))           # softplus(dt_bias) = dt
        self.A_log = nn.Parameter(torch.log(torch.empty(heads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(heads))
        self.norm = nn.LayerNorm(inner)
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def forward(self, u, mask):                                                    # u: batch x L x dim
        bsz, length, _ = u.shape
        z, xbc, dt = torch.split(self.in_proj(u), [self.inner, self.inner + 2 * self.n, self.heads], dim=-1)
        xbc = F.silu(self.conv(xbc.transpose(1, 2))[..., :length].transpose(1, 2))
        x, b, c = torch.split(xbc, [self.inner, self.n, self.n], dim=-1)
        with torch.autocast(device_type=u.device.type, enabled=False):
            dt = F.softplus(dt.float() + self.dt_bias) * mask[..., None]           # padding: dt = 0
            a = -torch.exp(self.A_log) * dt                                        # batch x L x heads
            x = x.float().reshape(bsz, length, self.heads, -1)
            expand = lambda t: t.float()[:, :, None].expand(bsz, length, self.heads, self.n)
            y = ssd(x * dt[..., None], a, expand(b), expand(c), self.chunk) + x * self.D[:, None]
        y = self.norm(y.reshape(bsz, length, self.inner).to(z.dtype) * F.silu(z))
        return self.out_proj(y)


class Mamba2Block(nn.Module):
    """Normalize -> Mamba-2-style SSM over time (forward and backward) -> residual."""

    def __init__(self, dim, heads=8, state_size=32, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.forward_ssm = Mamba2Mixer(dim, heads, state_size)
        self.backward_ssm = Mamba2Mixer(dim, heads, state_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        z = self.norm(x) * mask[..., None]
        y = self.forward_ssm(z, mask) + self.backward_ssm(z.flip(1), mask.flip(1)).flip(1)
        return x + self.drop(y)


class SSMBlock(nn.Module):
    """Normalize -> S4D over time (forward and backward) -> GELU -> gated linear mixing, with a residual."""

    def __init__(self, dim, state_size=64, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.forward_ssm, self.backward_ssm = S4D(dim, state_size), S4D(dim, state_size)
        self.mix = nn.Linear(dim, 2 * dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):                                                    # x: batch x L x dim
        z = (self.norm(x) * mask[..., None]).transpose(1, 2)                       # padding stays silent
        y = self.forward_ssm(z) + self.backward_ssm(z.flip(-1)).flip(-1)           # sees past and future
        y = self.drop(F.gelu(y)).transpose(1, 2)
        return x + self.drop(F.glu(self.mix(y), dim=-1))


# ----------------------------------------------------------------------------------------------- the two models
KEYWORDS = ["backward", "bed", "bird", "cat", "dog", "down", "eight", "five", "follow", "forward", "four", "go",
            "happy", "house", "learn", "left", "marvin", "nine", "no", "off", "on", "one", "right", "seven",
            "sheila", "six", "stop", "three", "tree", "two", "up", "visual", "wow", "yes", "zero"]


def make_block(kind, dim, dropout, heads=8):
    """kind 's4d': S4D with 64 states per channel; kind 'mamba2': Mamba-2-style SSM, 32 states per head."""
    if kind == "s4d":
        return SSMBlock(dim, 64, dropout)
    if kind == "mamba2":
        return Mamba2Block(dim, heads, 32, dropout)
    raise ValueError(kind)


class KeywordSSM(nn.Module):
    """One second of audio -> one of the 35 Speech Commands words."""

    def __init__(self, kind="s4d", n_mels=40, dim=128, layers=6, dropout=0.1, classes=len(KEYWORDS)):
        super().__init__()
        self.features = LogMel(n_mels)
        self.inp = nn.Linear(n_mels, dim)
        self.blocks = nn.ModuleList(make_block(kind, dim, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, classes)

    def forward_features(self, mel, mask):
        x = self.inp(mel)
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x) * mask[..., None]
        return self.out(x.sum(1) / mask.sum(1, keepdim=True))                     # average over time

    def forward(self, wave):
        mel, mask = self.features(wave)
        return self.forward_features(mel, mask)


# Characters the transcription model writes; index 0 is the CTC "blank" (no new character).
ALPHABET = " '" + "abcdefghijklmnopqrstuvwxyz"


def normalize_text(text):
    text = text.lower().replace("’", "'")
    text = "".join(c if c in ALPHABET else " " for c in text)
    return " ".join(text.split())


def encode_text(text):
    return [ALPHABET.index(c) + 1 for c in normalize_text(text)]


def ctc_greedy_decode(log_probs, lengths):
    """Takes the most likely symbol per frame, merges repeats and drops blanks."""
    best = log_probs.argmax(-1).cpu().numpy()
    texts = []
    for row, n in zip(best, lengths.tolist()):
        out, prev = [], 0
        for s in row[:n]:
            if s != prev and s != 0:
                out.append(ALPHABET[s - 1])
            prev = s
        texts.append("".join(out).strip())
    return texts


class SpeechToTextSSM(nn.Module):
    """A waveform of any length -> characters, trained with CTC (connectionist temporal classification)."""

    def __init__(self, kind="mamba2", n_mels=80, dim=256, layers=8, dropout=0.15):
        super().__init__()
        self.features = LogMel(n_mels)
        self.subsample = nn.Sequential(                                            # 10 ms -> 40 ms frames
            nn.Conv1d(n_mels, dim, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv1d(dim, dim, 3, stride=2, padding=1), nn.GELU())
        self.blocks = nn.ModuleList(make_block(kind, dim, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, len(ALPHABET) + 1)

    @staticmethod
    def output_lengths(frames):
        once = (frames - 1) // 2 + 1                     # each stride-2 convolution (kernel 3, padding 1)
        return (once - 1) // 2 + 1

    def forward_features(self, mel, mask):
        x = self.subsample(mel.transpose(1, 2)).transpose(1, 2)
        lengths = self.output_lengths(mask.sum(1))
        sub_mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        for block in self.blocks:
            x = block(x, sub_mask)
        return F.log_softmax(self.out(self.norm(x)).float(), dim=-1), lengths

    def forward(self, wave, wave_lengths=None):
        mel, mask = self.features(wave, wave_lengths)
        return self.forward_features(mel, mask)


# ----------------------------------------------------------------------------------------------- error rates
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rates(hypotheses, references):
    """Character and word error rates: edits needed to turn the output into the reference, per reference unit."""
    char_edits = sum(edit_distance(h, r) for h, r in zip(hypotheses, references))
    word_edits = sum(edit_distance(h.split(), r.split()) for h, r in zip(hypotheses, references))
    return char_edits / max(1, sum(len(r) for r in references)), word_edits / max(1, sum(len(r.split()) for r in references))
