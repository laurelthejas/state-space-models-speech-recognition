"""Streamlit app for version 2: keyword spotting (unchanged from version 1) and the new speech to text, which writes
sub-word pieces and can decode with a word list and a sub-word language model.

Run from the repository folder:  streamlit run v2/app.py
"""
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from safetensors.torch import load_file
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "v2")]
import ssm_speech as S  # noqa: E402
import ssm_speech_v2 as V  # noqa: E402

WEIGHTS = Path(os.environ.get("WEIGHTS", ROOT / "weights"))        # version 1 keyword models
WEIGHTS_V2 = Path(os.environ.get("WEIGHTS_V2", WEIGHTS / "v2"))      # version 2 speech to text
SAMPLES = Path(os.environ.get("SAMPLES", ROOT / "test" / "audio"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KWS, STT = "🎙️ Keyword spotting", "📝 Speech to text"
NAMES = {"s4d": "S4D", "mamba2": "Mamba-2-style SSM"}
MAX_SECONDS = 30                                   # both tabs use at most the first 30 seconds of a recording
LOWEST_RATE, HIGHEST_RATE = 8_000, 96_000          # sample rates the app accepts, in Hz

# The three ways of turning the speech model's output into text, as named in the language-model notebook's results.
BOTH, WORDS, PLAIN = "Word list and language model", "Word list", "Plain"
RESULT_KEY = {BOTH: "beam + word list + language model", WORDS: "beam + word list", PLAIN: "greedy"}
HOW = {BOTH: "Only listed words, and the language model ranks which sentence is likely. Slowest, fewest errors.",
       WORDS: "Only words from the 200,000-word list, so every word is a real word.",
       PLAIN: "The most likely piece at each moment. Fastest."}


class AudioError(ValueError):
    """A recording the app cannot use. Its message is shown on the page."""


class ModelMismatch(ValueError):
    """Weights trained with a different word list than ssm_speech.py. Its message is shown on the page."""


def check_matches(saved, expected, what):
    # The models answer with positions in a list, so a different list would give wrong words without any error.
    if list(saved) != list(expected):
        raise ModelMismatch(f"The weights in `{WEIGHTS.name}/` were trained with a different {what} than "
                            "ssm_speech.py, so their answers would be wrong.")


# Each model loads from either format: the .pt checkpoints the notebooks save, or the .safetensors files with
# config.json published on Hugging Face.
KEYWORD_PT, HUB_CONFIG = WEIGHTS / "keyword_ssm.pt", WEIGHTS / "config.json"
KEYWORD_HUB = [WEIGHTS / "keyword_s4d.safetensors", WEIGHTS / "keyword_mamba2.safetensors", HUB_CONFIG]
STT_PT, LM_PT = WEIGHTS_V2 / "speech_to_text_v2.pt", WEIGHTS_V2 / "language_model_v2.pt"
HUB_V2 = WEIGHTS_V2 / "config.json"
STT_HUB = [WEIGHTS_V2 / "speech_to_text.safetensors", HUB_V2]
LM_HUB = [WEIGHTS_V2 / "language_model.safetensors", WEIGHTS_V2 / "words.txt", HUB_V2]


def keyword_source():
    return "pt" if KEYWORD_PT.exists() else "hub" if all(p.exists() for p in KEYWORD_HUB) else None


def stt_source():
    return "pt" if STT_PT.exists() else "hub" if all(p.exists() for p in STT_HUB) else None


def lm_source():
    return "pt" if LM_PT.exists() else "hub" if all(p.exists() for p in LM_HUB) else None


@st.cache_resource(show_spinner="Loading the keyword models...")
def load_keyword_models(source):
    models, results = {}, {}
    if source == "pt":
        ckpt = torch.load(KEYWORD_PT, map_location=DEVICE, weights_only=True)
        check_matches(ckpt["keywords"], S.KEYWORDS, "word list")
        configs, states, results = ckpt["configs"], ckpt["models"], ckpt.get("results", {})
        configs = {kind: {"kind": kind, **c} for kind, c in configs.items()}
    else:
        hub = json.loads(HUB_CONFIG.read_text(encoding="utf-8"))["keyword_spotting"]
        check_matches(hub["keywords"], S.KEYWORDS, "word list")
        configs = {kind: m["config"] for kind, m in hub["models"].items()}
        states = {kind: load_file(WEIGHTS / m["file"]) for kind, m in hub["models"].items()}
        results = {kind: {"test_acc": m["test_accuracy"], "params": m["parameters"]} for kind, m in hub["models"].items()}
    for kind, state in states.items():
        model = S.KeywordSSM(**configs[kind]).to(DEVICE)
        model.load_state_dict(state)
        models[kind] = model.eval()
    return models, results


@st.cache_resource(show_spinner="Loading the speech-to-text model...")
def load_stt_model(source):
    """The speech model, its sub-word pieces, and its test results without a language model."""
    if source == "pt":
        ckpt = torch.load(STT_PT, map_location=DEVICE, weights_only=True)
        config, state, pieces, results = dict(ckpt["config"]), ckpt["model"], ckpt["subwords"], ckpt["results"]
    else:
        hub = json.loads(HUB_V2.read_text(encoding="utf-8"))["speech_to_text"]
        config, state, pieces, results = dict(hub["config"]), load_file(STT_HUB[0]), hub["subwords"], hub["results"]
    subwords = V.Subwords.from_json(pieces)
    model = V.SpeechToTextV2(config.pop("vocab"), **config).to(DEVICE)
    model.load_state_dict(state)
    return model.eval(), subwords, fingerprint(pieces), results


def fingerprint(pieces):
    """A short fingerprint of the word pieces, to check that the speech model and the language model share them."""
    return hashlib.sha256(pieces.encode("utf-8")).hexdigest()


@st.cache_resource(show_spinner="Loading the language model and the word list...")
def load_language_model(source, _subwords, speech_pieces):
    """The sub-word language model, the word list as a tree of pieces, the decoding settings chosen in the notebook,
    and the test results of the three ways of decoding. speech_pieces is the speech model's fingerprint(): a language
    model trained on other pieces would load without an error but write the wrong text, so it is refused."""
    if source == "pt":
        ckpt = torch.load(LM_PT, map_location=DEVICE, weights_only=True)
        config, state, words = dict(ckpt["config"]), ckpt["model"], ckpt["words"]
        decoding, results = ckpt["decoding"], ckpt["results"]
        lm_pieces = fingerprint(ckpt["subwords"]) if "subwords" in ckpt else None
    else:
        hub = json.loads(HUB_V2.read_text(encoding="utf-8"))["language_model"]
        config, state, decoding, results = dict(hub["config"]), load_file(LM_HUB[0]), hub["decoding"], hub["results"]
        words = LM_HUB[1].read_text(encoding="utf-8").split()
        lm_pieces = hub.get("subwords_sha256")
    if lm_pieces != speech_pieces:
        raise ModelMismatch(f"The language model in `{WEIGHTS_V2.name}/` does not use the same word pieces as the "
                            "speech model, so its text would be wrong. Use the files from the same version 2 training.")
    lm = V.SubwordLanguageModel(config.pop("vocab"), **config).to(DEVICE)
    lm.load_state_dict(state)
    return lm.eval(), V.WordTree(words, _subwords), decoding, results


def read_wav(data):
    """WAV bytes -> (mono float waveform at 16 kHz, whether it was cut to MAX_SECONDS). The cut happens before the
    conversion to 16 kHz, so a long file, or one that states an odd sample rate, costs no more than 30 seconds."""
    try:
        rate, wave = wavfile.read(io.BytesIO(data))
    except Exception:                               # the reader raises several kinds of error for a damaged file
        raise AudioError("This file could not be read as a WAV file.") from None
    if not LOWEST_RATE <= rate <= HIGHEST_RATE:
        raise AudioError(f"This file states a sample rate of {rate:,} Hz. The app accepts "
                         f"{LOWEST_RATE:,} to {HIGHEST_RATE:,} Hz.")
    cut = len(wave) > MAX_SECONDS * rate
    wave = wave[:MAX_SECONDS * rate]
    if wave.dtype.kind == "i":
        wave = wave.astype(np.float32) / np.iinfo(wave.dtype).max
    elif wave.dtype.kind == "u":
        wave = (wave.astype(np.float32) - 128) / 128
    wave = wave.astype(np.float32)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    return np.clip(S.resample(wave, rate), -1, 1), cut


def read_or_stop(data):
    # Reads the recording, or explains on the page why it cannot be used and ends this run of the page.
    try:
        wave, cut = read_wav(data)
    except AudioError as error:
        st.error(str(error))
        st.stop()
    st.audio(data)
    if cut:
        st.info(f"Only the first {MAX_SECONDS} seconds are used.")
    return wave


def loudest_second(wave):
    """The one-second window with the most energy. Shorter recordings are padded with silence."""
    if len(wave) <= S.SAMPLE_RATE:
        return np.pad(wave, (0, S.SAMPLE_RATE - len(wave)))
    # Energy of every one-second window from a running sum: one pass over the recording, however long it is.
    total = np.concatenate(([0.0], np.cumsum(wave.astype(np.float64) ** 2)))
    energy = total[S.SAMPLE_RATE:] - total[:-S.SAMPLE_RATE]
    start = int(energy[::160].argmax()) * 160
    return wave[start:start + S.SAMPLE_RATE]


def split_words(wave, max_words=10):
    """Finds the spoken words by the quieter pauses between them and returns (start, end) in samples for each.
    Loudness is measured every 10 ms. Anything clearly above the background level counts as speech, and gaps
    under 0.2 s are joined, since a word such as "seven" dips briefly in the middle."""
    hop = S.SAMPLE_RATE // 100
    frames = len(wave) // hop
    if frames < 10:
        return []
    db = 10 * np.log10((wave[:frames * hop].reshape(frames, hop) ** 2).mean(1) + 1e-10)
    floor, peak = np.percentile(db, 10), np.percentile(db, 99)
    if peak - floor < 12:                                   # no clear speech above the background
        return []
    speech = db > floor + 0.35 * (peak - floor)
    words, start, gap = [], None, 0
    for i, on in enumerate(np.append(speech, False)):
        if on:
            start, gap = (i if start is None else start), 0
        elif start is not None:
            gap += 1
            if gap > 20 or i == frames:                     # a pause longer than 0.2 s ends the word
                end = i - gap + 1
                if end - start >= 12:                       # at least 0.12 s: not a click
                    words.append((start * hop, end * hop))
                start, gap = None, 0
    return words[:max_words]


def word_window(wave, start, end):
    """One second of audio centered on a word, padded with silence at the edges of the recording."""
    center = (start + end) // 2
    left = center - S.SAMPLE_RATE // 2
    padded = np.pad(wave, (S.SAMPLE_RATE, S.SAMPLE_RATE))
    return padded[left + S.SAMPLE_RATE:left + 2 * S.SAMPLE_RATE]


def samples(prefix):
    return sorted(p for p in SAMPLES.glob(f"{prefix}*.wav")) if SAMPLES.exists() else []


def choose_audio(key, prefix):
    """Record, upload or pick a sample. Returns (wav bytes, sample path or None)."""
    sources = ["Record", "Upload a WAV file"] + (["Sample clips"] if samples(prefix) else [])
    source = st.radio("Audio", sources, horizontal=True, key=f"{key}_source")
    if source == "Record":
        recording = st.audio_input("Record from your microphone", key=f"{key}_record")
        return (recording.getvalue(), None) if recording else (None, None)
    if source == "Upload a WAV file":
        upload = st.file_uploader("WAV file", type=["wav"], key=f"{key}_upload")
        return (upload.getvalue(), None) if upload else (None, None)
    files = samples(prefix)
    name = st.selectbox("Sample clip", [p.stem for p in files], key=f"{key}_sample")
    path = files[[p.stem for p in files].index(name)]
    return path.read_bytes(), path


def accuracy(error_rate):
    # Accuracy is 100% minus the error rate. Extra inserted words can push an error rate past 100%, so it stops at 0.
    return max(0.0, 1 - error_rate)


def score_line(part, score):
    return f"{part} {accuracy(score['cer']):.1%} character accuracy and {accuracy(score['wer']):.1%} word accuracy"


st.set_page_config(page_title="SSM Speech v2", page_icon="🎙️", layout="wide")
st.title("🎙️ State Space Models for Speech")
st.caption("Version 2. Speech models built on state space layers and trained from random weights: one recognizes 35 spoken "
           "words, one transcribes English speech. Audio is converted to 16 kHz mono.")

with st.sidebar:
    st.header("ℹ️ About")
    st.caption(f"Device: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}")
    st.caption(f"Keyword models: {'loaded' if keyword_source() else 'not found'}")
    st.caption(f"Speech-to-text model, version 2: {'loaded' if stt_source() else 'not found'}")
    st.caption(f"Language model and word list, version 2: {'loaded' if lm_source() else 'not found'}")
    st.caption("Recordings stay on this computer. The app does not send audio anywhere.")

capability = st.radio("Choose a capability", [KWS, STT], index=1, horizontal=True)
st.divider()

if capability == KWS:
    st.write(f"Say one or more of the 35 words{', or pick a sample' if samples('keyword_') else ''}: the digits "
             "*zero* to *nine*, the commands *yes*, *no*, *up*, *down*, *left*, *right*, *on*, *off*, *stop*, *go*, "
             "*forward*, *backward*, *follow* and *learn*, and 11 other words such as *bed*, *bird*, *cat*, *dog*, "
             "*happy*, *house*, *tree*, *visual* and *wow*. Both models answer, so S4D can be compared "
             "with the Mamba-2-style SSM. The keyword models are the same as in version 1.")
    if not keyword_source():
        st.warning(f"Trained keyword models not found in `{WEIGHTS.name}/`. See the README for how to add them.")
        st.stop()
    try:
        models, results = load_keyword_models(keyword_source())
    except ModelMismatch as error:
        st.error(str(error))
        st.stop()
    data, _ = choose_audio("kws", "keyword_")
    if data:
        wave = read_or_stop(data)
        words = split_words(wave)
        if words:
            windows = [word_window(wave, start, end) for start, end in words]
        else:                                               # no clear pauses: use the loudest second
            windows = [loudest_second(wave)]
        x = torch.from_numpy(np.stack(windows)).to(DEVICE)
        for column, (kind, model) in zip(st.columns(len(models)), models.items()):
            with torch.no_grad():
                probs = torch.softmax(model(x), dim=-1).cpu()
            column.subheader(NAMES[kind])
            if len(windows) == 1:
                for rank, (p, c) in enumerate(zip(*probs[0].topk(3))):
                    if rank == 0 or p >= 0.01:                  # runner-ups only when they are at least 1%
                        column.progress(float(p), text=f"{S.KEYWORDS[c]}: {p:.0%}")
            else:
                column.markdown(" → ".join(f"**{S.KEYWORDS[c]}**" for c in probs.argmax(1)))
                for n, ((start, end), p) in enumerate(zip(words, probs), 1):
                    column.progress(float(p.max()), text=f"Word {n} ({start / S.SAMPLE_RATE:.1f}–"
                                                         f"{end / S.SAMPLE_RATE:.1f} s): {S.KEYWORDS[p.argmax()]}, {p.max():.0%}")
            if kind in results:
                column.caption(f"Test accuracy {results[kind]['test_acc']:.1%}, "
                               f"{results[kind]['params'] / 1e6:.2f}M parameters")
        st.caption("Each word is found by the pauses around it and cut to one second, the length the models were "
                   "trained on, so leave a short pause between words. The models always pick one of the 35 words.")
else:
    st.write("The model writes what it hears as pieces of words. It was trained on 961 hours of English read aloud "
             "by 2,338 speakers (LibriSpeech), so it does best on clear speech. Casual speech, strong accents and "
             "noisy recordings are harder for it.")
    if not stt_source():
        st.warning(f"The version 2 speech-to-text model was not found in `{WEIGHTS_V2.name}/`. "
                   "See the README for how to add it.")
        st.stop()
    model, subwords, speech_pieces, stt_results = load_stt_model(stt_source())
    try:
        language_model = load_language_model(lm_source(), subwords, speech_pieces) if lm_source() else None
    except ModelMismatch as error:
        st.error(str(error))
        st.stop()
    ways = [BOTH, WORDS, PLAIN] if language_model else [PLAIN]
    way = st.radio("Decoding", ways, horizontal=True, help="\n\n".join(f"**{w}:** {HOW[w]}" for w in ways))
    data, path = choose_audio("stt", "speech_")
    if data:
        wave = read_or_stop(data)
        if len(wave) < S.SAMPLE_RATE // 10:                # the spectrogram needs a little audio to work on
            st.warning("The recording is too short: under 0.1 seconds.")
            st.stop()
        start = time.time()
        with torch.no_grad(), st.spinner("Transcribing..."):
            log_probs, lengths = model(torch.from_numpy(wave)[None].to(DEVICE))
            if way == PLAIN:
                text = V.ctc_greedy_subwords(log_probs, lengths, subwords)[0]
            else:
                lm, tree, decoding, _ = language_model
                settings = dict(tree=tree, beam=decoding["beam"])
                if way == BOTH:
                    settings.update(lm=lm, alpha=decoding["alpha"], beta=decoding["beta"])
                text = V.beam_search_subwords([log_probs[0, :lengths[0]].float().cpu()], subwords, **settings)[0]
        seconds = time.time() - start
        st.subheader("Transcription")
        st.code(text or "(nothing recognized)", language=None)
        st.caption(f"{len(wave) / S.SAMPLE_RATE:.1f} seconds of audio transcribed in {seconds:.1f} seconds.")
        reference = path.with_suffix(".txt") if path else None
        if reference and reference.exists():
            truth = S.normalize_text(reference.read_text(encoding="utf-8"))
            cer, wer = S.error_rates([text], [truth])
            st.caption(f"Reference: {truth}")
            st.caption(f"Character accuracy {accuracy(cer):.1%}, word accuracy {accuracy(wer):.1%} for this clip.")
    # The test results of the decoding chosen above, on speakers not heard in training.
    tests = language_model[3] if language_model else {part: {"greedy": stt_results[part]}
                                                      for part in ("test-clean", "test-other")}
    st.caption(f"{way}, on LibriSpeech speakers not heard in training: "
               f"{score_line('test-clean', tests['test-clean'][RESULT_KEY[way]])}, "
               f"{score_line('test-other', tests['test-other'][RESULT_KEY[way]])}.")
