# 🧩 Versions

Both versions of speech to text are trained from random weights on LibriSpeech and measured on the same 2,620 test-clean recordings, by 40 speakers never heard in training. 💻 Version 1 was trained on one free T4 GPU in Google Colab, and version 2 on two free T4 GPUs in Kaggle. Keyword spotting is the same in both versions. Version 2 is recommended for speech to text: it makes fewer than half as many word errors and runs faster on a laptop.

## 📊 Results side by side

| | Measurement on test-clean | Version 1 | Version 2 |
|---|---|---|---|
| ⚡ | Plain decoding: character / word error rate | 7.9% / 24.9% | 3.7% / 9.7% |
| 📋 | With the word list: character / word error rate | not part of version 1 | 3.3% / 8.4% |
| 💬 | With the language model: character / word error rate | 5.4% / 13.5% | 2.9% / 5.6% (with the word list) |
| ⏱️ | Laptop CPU time for 10 seconds of speech, with the language model | under 4 seconds | about 1.6 seconds |

Version 2 was also measured on test-other, the harder LibriSpeech test set with less clear recordings (2,939 recordings by 33 speakers): character and word error rates of 10.7% and 22.7% with plain decoding, and 9.4% and 14.8% with the word list and the language model. Version 1 was not measured on it.

- 📉 **Fewer than half the word errors.** With the language model, version 2's word error rate is 5.6%, against 13.5% for version 1. Even its plain decoding (9.7%) beats version 1 with its language model.
- ⏸️ **Word breaks.** Version 2's output pieces mark where each word starts, and the word list allows a break only where one real word ends. Errors that are only about where a word starts make up about 10% of the remaining character errors.
- ⏱️ **Faster on a laptop, though four times larger.** Version 2 writes pieces of words instead of single letters, so its language model takes far fewer steps per sentence.

## 🔧 What changed

| | Version 1 | Version 2 |
|---|---|---|
| 🔤 What the model writes | 28 characters (a to z, space, apostrophe) and a blank | 1,000 pieces of words, learned from the training transcripts, and a blank |
| 🧠 Speech model | 8 Mamba-2-style blocks, 256 channels wide, 6.92 million parameters | 14 Mamba-2-style blocks, 384 channels wide, 26.6 million parameters |
| 📚 Training recordings | train-clean-100: 100.7 hours, 251 speakers | train-clean-100, train-clean-360 and train-other-500: 961.1 hours, 2,338 speakers |
| 🌧️ Practice changes to the audio | Speed up to 10% faster or slower, SpecAugment | The same, plus muffled or thin sound, generated noise, mains hum and volume changes |
| 💬 Language model | Letters, 3.34 million parameters, 45 minutes on every 14th sentence of the LibriSpeech text (305 million characters) | Pieces of words, 10.0 million parameters, 3.5 hours on all 40.4 million sentences (0.60 billion pieces read) |
| 📋 Word list | None | 200,000 words from the same text. Decoding writes only listed words |
| 🔁 Passes over the training recordings | 15 | 4 (on almost 10 times as much audio) |
| 💻 Trained on | Google Colab, one free T4 GPU: 99.9 minutes for speech, 45 minutes for the language model | Kaggle, two free T4 GPUs: 9.1 hours for speech, 3.5 hours for the language model |

## 📁 Where to find each version

| | Version 1 | Version 2 |
|---|---|---|
| 📓 Notebooks | `speech_to_text.ipynb`, `language_model.ipynb` (Colab) | `v2/speech_to_text_v2.ipynb`, `v2/language_model_v2.ipynb` (Kaggle) |
| 🖥️ App | `app.py` | `v2/app.py` |
| 🧩 Model code | `ssm_speech.py`, `ssm_language_model.py` | `v2/ssm_speech_v2.py`, which builds on the version 1 files |
| 💾 Weights | `weights/` | `weights/v2/` |

How version 2 works is explained in [DETAILS.md](DETAILS.md#-version-2).
