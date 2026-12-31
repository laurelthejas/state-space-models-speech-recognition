"""Version 2 of the speech recognizer: sub-words, rougher practice audio, and decoding that writes only real words.

It builds on ssm_speech.py (audio features, Mamba-2-style blocks, error rates) and ssm_language_model.py (the
language model that runs one step at a time). New in version 2:
- Sub-words: the model writes pieces of words such as "▁morn" + "ing", where ▁ marks the start of a word, so where a
  word begins is part of what the model predicts. The pieces are learned from the training transcripts.
- Rough audio: generated noise, hum, muffled or thin sound and volume changes during training, so the model meets
  recordings closer to everyday microphones.
- A word list, stored as a tree of sub-words: the beam search keeps only texts made of listed words, so a word break
  can only fall where one real word ends and the next begins.
"""
import math
from collections import Counter

import torch
import torch.nn as nn

from ssm_speech import ALPHABET, SAMPLE_RATE, SpeechToTextSSM, edit_distance, normalize_text
from ssm_language_model import SSMLanguageModel, _compact, _logsumexp

WORD_START = "▁"


# ----------------------------------------------------------------------------------------------- sub-words
def train_subwords(texts, vocab_size=1000):
    """Learns vocab_size sub-word pieces from normalized texts (byte-pair merges within each word)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement=WORD_START, prepend_scheme="always")
    tokenizer.decoder = decoders.Metaspace(replacement=WORD_START, prepend_scheme="always")
    letters = sorted(set(ALPHABET) - {" "}) + [WORD_START]
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=letters, show_progress=False)
    tokenizer.train_from_iterator(texts, trainer)
    return Subwords(tokenizer)


class Subwords:
    """Text <-> sub-word pieces. The speech model's output 0 is the CTC blank, so piece k is its output k + 1."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.size = tokenizer.get_vocab_size()
        self.pieces = [tokenizer.id_to_token(i) for i in range(self.size)]
        self.starts_word = [p.startswith(WORD_START) for p in self.pieces]

    def encode(self, text):
        return self.tokenizer.encode(normalize_text(text)).ids

    def decode(self, ids):
        return " ".join("".join(self.pieces[i] for i in ids).replace(WORD_START, " ").split())

    def to_json(self):
        return self.tokenizer.to_str()

    @classmethod
    def from_json(cls, text):
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_str(text))


def ctc_greedy_subwords(log_probs, lengths, subwords):
    """The most likely output per frame, repeats merged and blanks dropped, as text."""
    best = log_probs.argmax(-1).cpu().numpy()
    texts = []
    for row, n in zip(best, lengths.tolist()):
        ids, prev = [], 0
        for s in row[:n]:
            if s != prev and s != 0:
                ids.append(int(s) - 1)
            prev = s
        texts.append(subwords.decode(ids))
    return texts


# ----------------------------------------------------------------------------------------------- the models
class SpeechToTextV2(SpeechToTextSSM):
    """Version 1's design (strided convolutions, then Mamba-2-style blocks read forward and backward), wider and
    deeper, writing sub-word pieces instead of letters."""

    def __init__(self, vocab, kind="mamba2", n_mels=80, dim=384, layers=14, dropout=0.1):
        super().__init__(kind, n_mels, dim, layers, dropout)
        self.out = nn.Linear(dim, vocab + 1)                                       # the pieces and the blank


class SubwordLanguageModel(SSMLanguageModel):
    """Version 1's causal language model, reading and predicting sub-word pieces. Token `vocab` marks the end of a
    sentence and also starts each one."""

    def __init__(self, vocab, dim=384, layers=10, heads=8, state_size=32, dropout=0.1):
        super().__init__(dim, layers, heads, state_size, dropout)
        self.eos = vocab
        self.embed = nn.Embedding(vocab + 1, dim)
        self.out = nn.Linear(dim, vocab + 1)


# ----------------------------------------------------------------------------------------------- rough audio
def fast_length(n):
    """The smallest length of at least n made only of the factors 2, 3 and 5, which the FFT handles fastest. Rounding
    every batch to one of these few lengths also keeps the number of cached FFT plans on the GPU small."""
    best, five = 1 << (n - 1).bit_length(), 1
    while five < best:
        three = five
        while three < best:
            size = three
            while size < n:
                size *= 2
            best, three = min(best, size), three * 3
        five *= 5
    return best


def rough_audio(wave, lengths, chance=0.5):
    """Changes each recording of a batch (batch x samples, on any device) the way everyday microphones and rooms do.
    Each change is applied to a random half of the recordings, with random strength:
    muffled sound (fewer high tones), thin sound (less bass), generated noise (hiss, rumble or anything between) and
    mains hum, at 5 to 30 dB below the speech, then a volume change that sometimes clips the loudest parts."""
    bsz, n = wave.shape
    device = wave.device
    valid = (torch.arange(n, device=device)[None] < lengths[:, None]).float()
    chosen = lambda: (torch.rand(bsz, 1, device=device) < chance).float()
    uniform = lambda low, high: torch.empty(bsz, 1, device=device).uniform_(low, high)

    if device.type == "cuda":                       # each new FFT size keeps a plan in GPU memory, so keep only a few
        torch.backends.cuda.cufft_plan_cache[device.index].max_size = 32
    nf = fast_length(n)                             # the FFT runs on a zero-padded copy, cut back to n afterwards
    freqs = torch.fft.rfftfreq(nf, 1 / SAMPLE_RATE).to(device)[None]
    spectrum = torch.fft.rfft(wave.float(), n=nf, dim=-1)
    muffled = 1 / (1 + (freqs / uniform(2500, 7000)) ** 4)
    thin = 1 / (1 + (uniform(80, 400) / freqs.clamp_min(1.0)) ** 4)
    m, t = chosen(), chosen()
    speech = torch.fft.irfft(spectrum * (m * muffled + 1 - m) * (t * thin + 1 - t), n=nf, dim=-1)[:, :n] * valid

    power = (speech ** 2).sum(-1, keepdim=True) / valid.sum(-1, keepdim=True).clamp_min(1)
    colour = torch.randint(0, 3, (bsz, 1), device=device).float()                 # 0 hiss, 1 between, 2 rumble
    shaped = torch.randn(bsz, freqs.shape[1], dtype=torch.cfloat, device=device) * freqs.clamp_min(20.0) ** (-colour / 2)
    noise = torch.fft.irfft(shaped, n=nf, dim=-1)[:, :n]
    mains = torch.where(torch.rand(bsz, 1, device=device) < 0.5, 50.0, 60.0)
    seconds = torch.arange(n, device=device)[None] / SAMPLE_RATE
    hum = sum(torch.sin(2 * math.pi * k * mains * seconds + uniform(0, 2 * math.pi)) / k for k in (1, 2, 3))
    for extra in (noise, hum):
        extra_power = (extra ** 2).mean(-1, keepdim=True).clamp_min(1e-12)
        gain = torch.sqrt(power / extra_power * 10 ** (-uniform(5, 30) / 10))
        speech = speech + chosen() * gain * extra * valid

    v = chosen()
    speech = speech * (v * 10 ** (uniform(-12, 12) / 20) + 1 - v)
    return speech.clamp(-1, 1) * valid


# ----------------------------------------------------------------------------------------------- word list
def build_word_list(sentences, size=200_000):
    """The `size` most frequent words of normalized sentences."""
    counts = Counter()
    for sentence in sentences:
        counts.update(sentence.split())
    return [w for w, _ in counts.most_common(size)]


class WordTree:
    """A word list as a tree of sub-word pieces: each path from the root to a marked node spells one listed word."""

    def __init__(self, words, subwords):
        self.children, self.is_word = [{}], [False]
        for word in words:
            node = 0
            for piece in subwords.encode(word):
                child = self.children[node].get(piece)
                if child is None:
                    child = len(self.children)
                    self.children[node][piece] = child
                    self.children.append({})
                    self.is_word.append(False)
                node = child
            self.is_word[node] = True
        self.starts_word = subwords.starts_word
        self.words = len(words)

    def step(self, node, piece):
        """The node after one more piece, or None when no listed word continues this way. A piece that starts a word
        is allowed only after a complete word (or at the beginning)."""
        if self.starts_word[piece]:
            if node != 0 and not self.is_word[node]:
                return None
            node = 0
        elif node == 0:
            return None
        return self.children[node].get(piece)

    def complete(self, node):
        return node == 0 or self.is_word[node]


# ----------------------------------------------------------------------------------------------- beam search
class _SubwordSearch:
    """The beam search state of one recording, as in version 1, with sub-word pieces instead of letters.

    Each beam maps a prefix (a tuple of piece ids) to [log P(ending in blank), log P(ending in a piece)]. With a word
    tree, each prefix also has its place in the tree; with a language model, its log P_lm, next-piece
    log-probabilities and state."""

    def __init__(self, log_probs, tree, use_lm, alpha, beta, beam, prune, blank_skip, top):
        lp = log_probs.float().cpu()
        values, ids = lp[:, 1:].topk(min(top, lp.shape[1] - 1), dim=-1)
        self.blank = lp[:, 0].tolist()
        self.candidates = [[(i, v) for i, v in zip(row_i, row_v) if v > prune]
                           for row_i, row_v in zip(ids.tolist(), values.tolist())]
        self.frames = len(self.blank)
        self.tree, self.use_lm, self.alpha, self.beta, self.beam = tree, use_lm, alpha, beta, beam
        self.skip = math.log(blank_skip)
        self.beams = {(): [0.0, -math.inf]}
        self.node = {(): 0}
        self.lm_score, self.lm_next, self.lm_state = {(): 0.0}, {}, {}

    def total(self, prefix, probs):
        score = _logsumexp(*probs) + self.beta * len(prefix)
        return score + self.alpha * self.lm_score[prefix] if self.use_lm else score

    def advance(self, t):
        blank = self.blank[t]
        if blank > self.skip:
            self.beams = {p: [_logsumexp(pb, pnb) + blank, -math.inf] for p, (pb, pnb) in self.beams.items()}
            return []
        nxt = {}
        for prefix, (pb, pnb) in self.beams.items():
            entry = nxt.setdefault(prefix, [-math.inf, -math.inf])
            entry[0] = _logsumexp(entry[0], pb + blank, pnb + blank)
            for piece, p in self.candidates[t]:
                repeat = prefix and prefix[-1] == piece
                if repeat:                                     # the same piece continues: no new piece, always allowed
                    entry[1] = _logsumexp(entry[1], pnb + p)
                extended = prefix + (piece,)
                if extended not in self.node:
                    node = self.tree.step(self.node[prefix], piece) if self.tree else 0
                    if node is None:
                        continue
                    self.node[extended] = node
                new = nxt.setdefault(extended, [-math.inf, -math.inf])
                if repeat:
                    new[1] = _logsumexp(new[1], pb + p)          # a repeated piece needs a blank in between
                else:
                    new[1] = _logsumexp(new[1], pb + p, pnb + p)
                if extended not in self.lm_score:
                    self.lm_score[extended] = self.lm_score[prefix] + (self.lm_next[prefix][piece] if self.use_lm else 0.0)
        self.beams = dict(sorted(nxt.items(), key=lambda kv: self.total(*kv), reverse=True)[:self.beam])
        return [p for p in self.beams if p not in self.lm_next] if self.use_lm else []

    def forget(self):
        self.node = {p: self.node[p] for p in self.beams}
        self.lm_score = {p: self.lm_score[p] for p in self.beams}
        self.lm_next = {p: v for p, v in self.lm_next.items() if p in self.beams}
        self.lm_state = {p: v for p, v in self.lm_state.items() if p in self.beams}

    def best(self, eos):
        def final(prefix):
            score = self.total(prefix, self.beams[prefix])
            if self.use_lm:
                score += self.alpha * self.lm_next[prefix][eos]
            return score
        finished = [p for p in self.beams if not self.tree or self.tree.complete(self.node[p])]
        return max(finished or list(self.beams), key=final)


@torch.no_grad()
def beam_search_subwords(log_probs_list, subwords, tree=None, lm=None, alpha=0.5, beta=1.0, beam=16, prune=-8.0,
                         blank_skip=0.999, top=12):
    """CTC prefix beam search over sub-word pieces for several recordings at once.

    tree: a WordTree, so only listed words are written (None: any pieces). lm: a SubwordLanguageModel (None: speech
    scores only). Each candidate text is scored by log P_speech + alpha * log P_lm + beta * (number of pieces). In each
    frame only the `top` most likely pieces above `prune` are tried. Returns the best text for each recording."""
    use_lm = lm is not None
    searches = [_SubwordSearch(lp, tree, use_lm, alpha, beta, beam, prune, blank_skip, top) for lp in log_probs_list]
    eos = lm.eos if use_lm else None
    if use_lm:
        device = next(lm.parameters()).device
        dist, states = lm.step(torch.full((len(searches),), eos, device=device), lm.start(len(searches), device))
        for k, (s, row) in enumerate(zip(searches, dist.cpu().tolist())):
            s.lm_next[()] = row
            s.lm_state[()] = [(conv[k:k + 1], h[k:k + 1]) for conv, h in states]
    for t in range(max((s.frames for s in searches), default=0)):
        active = [s for s in searches if t < s.frames]
        todo = [(s, p) for s in active for p in s.advance(t)]
        if todo:
            parents = [s.lm_state[p[:-1]] for s, p in todo]
            states = [(torch.cat([par[i][0] for par in parents]), torch.cat([par[i][1] for par in parents]))
                      for i in range(len(parents[0]))]
            last = torch.tensor([p[-1] for _, p in todo], device=states[0][0].device)
            dist, states = lm.step(last, states)
            for k, ((s, p), row) in enumerate(zip(todo, dist.cpu().tolist())):
                s.lm_next[p] = row
                s.lm_state[p] = [(conv[k:k + 1], h[k:k + 1]) for conv, h in states]
        for s in active:
            s.forget()
            if t == s.frames - 1:
                s.lm_state = {}
        if todo:
            _compact(searches)
    return [subwords.decode(s.best(eos)) for s in searches]


# ----------------------------------------------------------------------------------------------- word breaks
def word_break_share(hypotheses, references):
    """The share of character errors that are only about spaces: errors that disappear when the spaces are removed,
    such as "an ice" for "a nice". Returns (that share, all character errors)."""
    edits = sum(edit_distance(h, r) for h, r in zip(hypotheses, references))
    without = sum(edit_distance(h.replace(" ", ""), r.replace(" ", "")) for h, r in zip(hypotheses, references))
    return (edits - without) / max(1, edits), edits
