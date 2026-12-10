"""A character-level language model built from Mamba-2-style layers, and CTC beam search that uses it.

The speech-to-text model writes letters from sound alone. This module adds knowledge of English text:
- SSMLanguageModel reads text one character at a time, forward only, and predicts the next character. Because an
  SSM carries a fixed-size state, it can also run step by step: each new character costs one state update.
- ctc_beam_search keeps the most likely transcriptions while reading the speech model's output, and ranks them by
  what the speech model heard plus how likely the language model finds the text (shallow fusion).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ssm_speech import ALPHABET, Mamba2Mixer

# The language model's characters: the speech model's 28 characters, plus an end-of-sentence marker, which also
# starts each sentence.
EOS = len(ALPHABET)
LM_VOCAB = len(ALPHABET) + 1


def lm_encode(text):
    """Normalized text -> token ids (no end marker)."""
    return [ALPHABET.index(c) for c in text]


class CausalMamba2Block(nn.Module):
    """Normalize -> Mamba-2-style SSM over time (forward only) -> residual."""

    def __init__(self, dim, heads=8, state_size=32, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mixer = Mamba2Mixer(dim, heads, state_size)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        return x + self.drop(self.mixer(self.norm(x) * mask[..., None], mask))

    def step(self, x, state):
        """One character for a batch: x is batch x dim; state is (convolution inputs, SSM state)."""
        y, state = mixer_step(self.mixer, self.norm(x), state)
        return x + y, state


def mixer_step(m, u, state):
    """Mamba2Mixer.forward for a single time step, carrying its state. u: batch x dim."""
    conv_in, h = state                                         # batch x conv_dim x 3, batch x heads x P x N
    z, xbc, dt = torch.split(m.in_proj(u), [m.inner, m.inner + 2 * m.n, m.heads], dim=-1)
    window = torch.cat([conv_in, xbc[..., None]], dim=-1)      # the last 4 inputs of the short convolution
    xbc = F.silu((window * m.conv.weight[:, 0, :]).sum(-1) + m.conv.bias)
    x, b, c = torch.split(xbc, [m.inner, m.n, m.n], dim=-1)
    dt = F.softplus(dt.float() + m.dt_bias)                    # batch x heads
    decay = torch.exp(-torch.exp(m.A_log) * dt)
    x = x.float().view(x.shape[0], m.heads, -1)                # batch x heads x P
    h = decay[..., None, None] * h + (x * dt[..., None])[..., None] * b.float()[:, None, None, :]
    y = (h * c.float()[:, None, None, :]).sum(-1) + x * m.D[:, None]
    y = m.norm(y.reshape(y.shape[0], m.inner).to(z.dtype) * F.silu(z))
    return m.out_proj(y), (window[..., 1:], h)


class SSMLanguageModel(nn.Module):
    """Characters -> the probability of the next character, at every position."""

    def __init__(self, dim=256, layers=8, heads=8, state_size=32, dropout=0.1):
        super().__init__()
        self.embed = nn.Embedding(LM_VOCAB, dim)
        self.blocks = nn.ModuleList(CausalMamba2Block(dim, heads, state_size, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, LM_VOCAB)

    def forward(self, tokens, mask=None):                     # tokens: batch x length
        if mask is None:
            mask = torch.ones_like(tokens, dtype=torch.bool)
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, mask)
        return self.out(self.norm(x))                          # batch x length x LM_VOCAB (scores, not normalized)

    def start(self, batch, device):
        """The state before any character: zeros in every layer."""
        states = []
        for block in self.blocks:
            m = block.mixer
            states.append((torch.zeros(batch, m.inner + 2 * m.n, 3, device=device),
                           torch.zeros(batch, m.heads, m.inner // m.heads, m.n, device=device)))
        return states

    @torch.no_grad()
    def step(self, tokens, states):
        """Reads one character per batch row. Returns next-character log-probabilities and the new states."""
        x = self.embed(tokens)
        new = []
        for block, state in zip(self.blocks, states):
            x, state = block.step(x, state)
            new.append(state)
        return F.log_softmax(self.out(self.norm(x)).float(), dim=-1), new


def _logsumexp(*values):
    m = max(values)
    if m == -math.inf:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in values))


class _Search:
    """The beam search state of one recording.

    Each beam maps a prefix (a tuple of ALPHABET indices) to [log P(ending in blank), log P(ending in a character)].
    With a language model, each beam also keeps its log P_lm, its next-character log-probabilities and its state."""

    def __init__(self, log_probs, use_lm, alpha, beta, beam, prune, blank_skip):
        self.frames = log_probs.float().cpu().tolist()
        self.use_lm, self.alpha, self.beta, self.beam, self.prune = use_lm, alpha, beta, beam, prune
        self.skip = math.log(blank_skip)
        self.beams = {(): [0.0, -math.inf]}
        self.lm_score, self.lm_next, self.lm_state = {(): 0.0}, {}, {}

    def total(self, prefix, probs):
        score = _logsumexp(*probs) + self.beta * len(prefix)
        return score + self.alpha * self.lm_score[prefix] if self.use_lm else score

    def advance(self, t):
        """Reads frame t. Returns the surviving prefixes that still need a language-model step."""
        frame = self.frames[t]
        blank = frame[0]
        if blank > self.skip:                                  # almost surely a blank: only update the scores
            self.beams = {p: [_logsumexp(pb, pnb) + blank, -math.inf] for p, (pb, pnb) in self.beams.items()}
            return []
        candidates = [(c - 1, frame[c]) for c in range(1, len(frame)) if frame[c] > self.prune]
        nxt = {}
        for prefix, (pb, pnb) in self.beams.items():
            entry = nxt.setdefault(prefix, [-math.inf, -math.inf])
            entry[0] = _logsumexp(entry[0], pb + blank, pnb + blank)
            for ch, p in candidates:
                extended = prefix + (ch,)
                new = nxt.setdefault(extended, [-math.inf, -math.inf])
                if prefix and prefix[-1] == ch:
                    entry[1] = _logsumexp(entry[1], pnb + p)     # the same character continues
                    new[1] = _logsumexp(new[1], pb + p)          # a repeated character needs a blank in between
                else:
                    new[1] = _logsumexp(new[1], pb + p, pnb + p)
                if extended not in self.lm_score:
                    self.lm_score[extended] = self.lm_score[prefix] + (self.lm_next[prefix][ch] if self.use_lm else 0.0)
        self.beams = dict(sorted(nxt.items(), key=lambda kv: self.total(*kv), reverse=True)[:self.beam])
        return [p for p in self.beams if p not in self.lm_next] if self.use_lm else []

    def forget(self):
        """Keeps only what the surviving beams need."""
        self.lm_score = {p: self.lm_score[p] for p in self.beams}
        self.lm_next = {p: v for p, v in self.lm_next.items() if p in self.beams}
        self.lm_state = {p: v for p, v in self.lm_state.items() if p in self.beams}

    def best(self):
        def final(prefix):
            score = self.total(prefix, self.beams[prefix])
            if self.use_lm:                                    # the sentence should end here
                score += self.alpha * self.lm_next[prefix][EOS]
            return score
        return "".join(ALPHABET[c] for c in max(self.beams, key=final)).strip()


@torch.no_grad()
def ctc_beam_search_batch(log_probs_list, lm=None, alpha=0.5, beta=1.0, beam=16, prune=-8.0, blank_skip=0.999):
    """CTC prefix beam search for several recordings at once, optionally with the language model (shallow fusion).

    log_probs_list: one frames x (1 + len(ALPHABET)) tensor per recording, from the speech model; index 0 = blank.
    Each candidate text is scored by log P_speech + alpha * log P_lm + beta * (number of characters); beta offsets the
    language model's per-character cost, so short outputs are not favored. Characters whose speech score is below
    `prune` in a frame are skipped, as are new characters in frames that are at least `blank_skip` sure of a blank.
    The recordings advance together, so each language-model step serves the new beams of all of them at once.
    Returns the best text for each recording."""
    use_lm = lm is not None
    searches = [_Search(lp, use_lm, alpha, beta, beam, prune, blank_skip) for lp in log_probs_list]
    if use_lm:
        device = next(lm.parameters()).device
        dist, states = lm.step(torch.full((len(searches),), EOS, device=device), lm.start(len(searches), device))
        for k, (s, row) in enumerate(zip(searches, dist.cpu().tolist())):
            s.lm_next[()] = row
            s.lm_state[()] = [(conv[k:k + 1], h[k:k + 1]) for conv, h in states]
    for t in range(max(len(s.frames) for s in searches)):
        active = [s for s in searches if t < len(s.frames)]
        todo = [(s, p) for s in active for p in s.advance(t)]
        if todo:                                               # one language-model step for every new beam
            parents = [s.lm_state[p[:-1]] for s, p in todo]
            states = [(torch.cat([par[i][0] for par in parents]), torch.cat([par[i][1] for par in parents]))
                      for i in range(len(parents[0]))]
            last = torch.tensor([p[-1] for _, p in todo], device=states[0][0].device)
            dist, states = lm.step(last, states)
            for k, ((s, p), row) in enumerate(zip(todo, dist.cpu().tolist())):
                s.lm_next[p] = row
                s.lm_state[p] = [(conv[k:k + 1], h[k:k + 1]) for conv, h in states]   # views, not copies
        for s in active:
            s.forget()
            if t == len(s.frames) - 1:
                s.lm_state = {}                                # finished: only the scores are still needed
        if todo:
            _compact(searches)
    return [s.best() for s in searches]


def _compact(searches):
    """Copies the language-model states of all surviving beams into one fresh block per layer.

    The states are views into the batches they were computed in; a view keeps its whole batch in memory. Copying the
    survivors once per step lets every older batch be freed, so memory stays at about one step's worth."""
    live = [(s, p) for s in searches for p in s.lm_state]
    if not live:
        return
    layers = len(live[0][0].lm_state[live[0][1]])
    blocks = [(torch.cat([s.lm_state[p][i][0] for s, p in live]), torch.cat([s.lm_state[p][i][1] for s, p in live]))
              for i in range(layers)]
    for k, (s, p) in enumerate(live):
        s.lm_state[p] = [(conv[k:k + 1], h[k:k + 1]) for conv, h in blocks]


def ctc_beam_search(log_probs, lm=None, **settings):
    """ctc_beam_search_batch for a single recording."""
    return ctc_beam_search_batch([log_probs], lm, **settings)[0]
