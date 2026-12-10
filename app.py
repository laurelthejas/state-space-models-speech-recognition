"""Streamlit app for the state space speech models: keyword spotting and speech to text."""
import io
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from safetensors.torch import load_file
from scipy.io import wavfile

import ssm_language_model as L
import ssm_speech as S

ROOT = Path(__file__).parent
WEIGHTS = Path(os.environ.get("WEIGHTS", ROOT / "weights"))
SAMPLES = Path(os.environ.get("SAMPLES", ROOT / "test" / "audio"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KWS, STT = "🎙️ Keyword spotting", "📝 Speech to text"
NAMES = {"s4d": "S4D", "mamba2": "Mamba-2-style SSM"}

# The models load from either format in weights/: the .pt checkpoints the notebooks save, or the .safetensors
# files and config.json published on Hugging Face.
KEYWORD_PT, STT_PT = WEIGHTS / "keyword_ssm.pt", WEIGHTS / "speech_to_text_ssm.pt"
HUB_CONFIG = WEIGHTS / "config.json"
KEYWORD_HUB = [WEIGHTS / "keyword_s4d.safetensors", WEIGHTS / "keyword_mamba2.safetensors", HUB_CONFIG]
STT_HUB = [WEIGHTS / "speech_to_text.safetensors", HUB_CONFIG]
LM_PT, LM_HUB = WEIGHTS / "ssm_language_model.pt", [WEIGHTS / "language_model.safetensors", HUB_CONFIG]


def keyword_source():
    return "pt" if KEYWORD_PT.exists() else "hub" if all(p.exists() for p in KEYWORD_HUB) else None


def stt_source():
    return "pt" if STT_PT.exists() else "hub" if all(p.exists() for p in STT_HUB) else None


@st.cache_resource(show_spinner="Loading the keyword models...")
def load_keyword_models(source):
    models, results = {}, {}
    if source == "pt":
        ckpt = torch.load(KEYWORD_PT, map_location=DEVICE, weights_only=True)
        configs, states, results = ckpt["configs"], ckpt["models"], ckpt.get("results", {})
        configs = {kind: {"kind": kind, **c} for kind, c in configs.items()}
    else:
        hub = json.loads(HUB_CONFIG.read_text(encoding="utf-8"))["keyword_spotting"]
        assert hub["keywords"] == S.KEYWORDS, "config.json lists different words than ssm_speech.py"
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
    if source == "pt":
        ckpt = torch.load(STT_PT, map_location=DEVICE, weights_only=True)
        config, state, results = ckpt["config"], ckpt["model"], ckpt.get("results", {})
    else:
        hub = json.loads(HUB_CONFIG.read_text(encoding="utf-8"))["speech_to_text"]
        assert hub["alphabet"] == S.ALPHABET, "config.json uses a different alphabet than ssm_speech.py"
        config, state = hub["config"], load_file(WEIGHTS / hub["file"])
        results = {"test_cer": hub["test_cer"], "test_wer": hub["test_wer"]}
    model = S.SpeechToTextSSM(**config).to(DEVICE)
    model.load_state_dict(state)
    return model.eval(), results


def lm_source():
    if LM_PT.exists():
        return "pt"
    if all(p.exists() for p in LM_HUB) and "language_model" in json.loads(HUB_CONFIG.read_text(encoding="utf-8")):
        return "hub"
    return None


@st.cache_resource(show_spinner="Loading the language model...")
def load_language_model(source):
    """The character-level language model and its decoding settings (alpha, beta, beam) chosen in the notebook."""
    if source == "pt":
        ckpt = torch.load(LM_PT, map_location=DEVICE, weights_only=True)
        config, state, decoding = ckpt["config"], ckpt["model"], ckpt["decoding"]
    else:
        hub = json.loads(HUB_CONFIG.read_text(encoding="utf-8"))["language_model"]
        config, state, decoding = hub["config"], load_file(WEIGHTS / hub["file"]), hub["decoding"]
    lm = L.SSMLanguageModel(**config).to(DEVICE)
    lm.load_state_dict(state)
    return lm.eval(), decoding


def read_wav(data):
    """WAV bytes -> mono float waveform at 16 kHz."""
    rate, wave = wavfile.read(io.BytesIO(data))
    if wave.dtype.kind == "i":
        wave = wave.astype(np.float32) / np.iinfo(wave.dtype).max
    elif wave.dtype.kind == "u":
        wave = (wave.astype(np.float32) - 128) / 128
    wave = wave.astype(np.float32)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    return np.clip(S.resample(wave, rate), -1, 1)


def loudest_second(wave):
    """The one-second window with the most energy; shorter recordings are padded with silence."""
    if len(wave) <= S.SAMPLE_RATE:
        return np.pad(wave, (0, S.SAMPLE_RATE - len(wave)))
    energy = np.convolve(wave ** 2, np.ones(S.SAMPLE_RATE), mode="valid")
    start = int(energy[::160].argmax()) * 160
    return wave[start:start + S.SAMPLE_RATE]


def split_words(wave, max_words=10):
    """Finds the spoken words by the quieter pauses between them and returns (start, end) in samples for each.
    Loudness is measured every 10 ms; anything clearly above the background level counts as speech, and gaps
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


st.set_page_config(page_title="SSM Speech", page_icon="🎙️", layout="wide")
st.title("🎙️ State Space Models for Speech")
st.caption("Speech models built on state space layers and trained from random weights: one recognizes 35 spoken "
           "words, one transcribes English speech. Audio is converted to 16 kHz mono.")

with st.sidebar:
    st.header("ℹ️ About")
    st.caption(f"Device: {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'}")
    st.caption(f"Keyword models: {'loaded' if keyword_source() else 'not found'}")
    st.caption(f"Speech-to-text model: {'loaded' if stt_source() else 'not found'}")
    st.caption("Recordings stay on this computer; the app does not send audio anywhere.")

capability = st.radio("Choose a capability", [KWS, STT], horizontal=True)
st.divider()

if capability == KWS:
    st.write(f"Say one or more of the 35 words{', or pick a sample' if samples('keyword_') else ''}: the digits "
             "*zero* to *nine*, the commands *yes*, *no*, *up*, *down*, *left*, *right*, *on*, *off*, *stop*, *go*, "
             "*forward*, *backward*, *follow* and *learn*, and 11 other words such as *bed*, *bird*, *cat*, *dog*, "
             "*happy*, *house*, *tree*, *visual* and *wow*. Both models answer, so you can compare S4D "
             "with the Mamba-2-style SSM.")
    if not keyword_source():
        st.warning(f"Trained keyword models not found in `{WEIGHTS.name}/`. See the README for how to add them.")
        st.stop()
    models, results = load_keyword_models(keyword_source())
    data, _ = choose_audio("kws", "keyword_")
    if data:
        wave = read_wav(data)
        st.audio(data)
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
    st.write("The model writes what it hears, character by character. It was trained on about 100 hours of "
             "English read aloud by 251 speakers (LibriSpeech), so it does best on clear, read speech; casual "
             "speech, strong accents and noisy recordings are harder for it.")
    if not stt_source():
        st.warning(f"Trained speech-to-text model not found in `{WEIGHTS.name}/`. See the README for how to add it.")
        st.stop()
    model, results = load_stt_model(stt_source())
    language_model = load_language_model(lm_source()) if lm_source() else None
    use_lm = language_model is not None and language_model[1]["alpha"] > 0 and st.toggle(
        "Correct spelling with the language model", value=True,
        help="Beam search that also asks the character-level language model which text is likely. Slower, "
             "usually fewer misspelled words.")
    data, path = choose_audio("stt", "speech_")
    if data:
        wave = read_wav(data)
        st.audio(data)
        if len(wave) > 30 * S.SAMPLE_RATE:
            st.info("Only the first 30 seconds are transcribed.")
            wave = wave[:30 * S.SAMPLE_RATE]
        with torch.no_grad(), st.spinner("Transcribing..."):
            log_probs, lengths = model(torch.from_numpy(wave)[None].to(DEVICE))
            if use_lm:
                lm, decoding = language_model
                text = L.ctc_beam_search(log_probs[0, :lengths[0]], lm, **decoding)
            else:
                text = S.ctc_greedy_decode(log_probs, lengths)[0]
        st.subheader("Transcription")
        st.code(text or "(nothing recognized)", language=None)
        reference = path.with_suffix(".txt") if path else None
        if reference and reference.exists():
            truth = S.normalize_text(reference.read_text(encoding="utf-8"))
            cer, wer = S.error_rates([text], [truth])
            st.caption(f"Reference: {truth}")
            st.caption(f"Character error rate {cer:.1%}, word error rate {wer:.1%} for this clip.")
        if results:
            st.caption(f"On LibriSpeech test-clean (speakers not heard in training): character error rate {results['test_cer']:.1%}, "
                       f"word error rate {results['test_wer']:.1%}.")
