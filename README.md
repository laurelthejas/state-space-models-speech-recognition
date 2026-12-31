# 🎙️ State Space Models for Speech Recognition

Speech recognition with state space models (SSMs): neural networks that read audio step by step while carrying a fixed-size memory, their state. All models are written in PyTorch and trained from scratch, with no pretrained model: a speech-to-text model, a language model that helps it choose real words, and two keyword spotters. Version 2 of speech to text was trained on 961 hours of LibriSpeech on two free Kaggle T4 GPUs.

| Task | Input → output | Model | Parameters | Test result |
|---|---|---|---|---|
| 🎙️ Keyword spotting | 1 second of audio → 1 of 35 words | S4D | 1.21M | 95.5% accuracy |
| | | Mamba-2-style SSM | 1.33M | 96.3% accuracy |
| 📝 Speech to text, version 2 | English speech → text | Mamba-2-style SSM | 26.6M | 3.7% CER, 9.7% WER |
| | | + 200,000-word list and Mamba-2-style language model | +10.0M | 2.9% CER, 5.6% WER |

Results are on speakers not heard in training: 11,005 Speech Commands and 2,620 LibriSpeech test-clean recordings. CER and WER are the character and word error rates: lower is better. Version 1 of speech to text (6.92M + 3.34M parameters, 100 hours of training audio) reached 5.4% CER and 13.5% WER, so version 2 makes fewer than half as many word errors and is the recommended version. [VERSIONS.md](VERSIONS.md) compares the two.

**How the two SSMs differ**

- **S4D** (Gu et al., 2022) updates its state the same way at every step, so it can process a whole recording at once.
- **The Mamba-2-style SSM** (Dao and Gu, 2024) decides at every step, from the sound itself, what to keep and what to take in. It follows the Mamba-2 paper but is written from scratch, without the `mamba-ssm` package, and is checked against a step-by-step version of its equations.

**How version 2 gets the words right**

- 🔤 **Pieces of words:** the model writes 1,000 pieces such as *▁morn* + *ing*, where ▁ marks the start of a word, so where each word begins is part of what it predicts.
- 📋 **A word list:** decoding keeps only texts made of the 200,000 most common words of public-domain books, so made-up spellings such as *fervvent* cannot appear and a word can only end where a real word ends.
- 💬 **A language model:** trained for 3.5 hours on 40.4 million sentences of public-domain books, it ranks which of the candidate sentences is likely English, and puts back short words the ear missed: *you allow me to suggest* becomes *you will allow me to suggest*.

How a recording becomes an answer, shown for version 1, which writes letters. Version 2 writes pieces of words the same way:

![The recording becomes a spectrogram, and the SSM layers read it in order. For keyword spotting they give one score for each of 35 words, and the highest wins. For speech to text they give letter scores every 40 ms, and beam search turns them into text, helped by a separate SSM language model that rates each spelling.](images/ssm_flow.svg)

📘 [DETAILS.md](DETAILS.md) explains how everything works, step by step. 🤗 The trained models are on [Hugging Face](https://huggingface.co/laurelthejas/state-space-models-speech-recognition).

## 🖥️ Try the app

The app runs the trained models locally, with no GPU needed. Record with a microphone or upload a WAV file.

- 🎙️ **Keyword spotting:** say one or more of the 35 words with a short pause between them. Both models answer for each word.
- 📝 **Speech to text:** transcribes up to 30 seconds of English speech. A *Decoding* choice switches between plain decoding, the word list, and the word list with the language model, so the three can be compared.

Requirements: Python 3.11 or newer.

```
git clone https://github.com/laurelthejas/state-space-models-speech-recognition.git
cd state-space-models-speech-recognition
python -m venv .venv
.venv\Scripts\activate          (macOS or Linux: source .venv/bin/activate)
pip install -r requirements.txt huggingface_hub
hf download laurelthejas/state-space-models-speech-recognition keyword_s4d.safetensors keyword_mamba2.safetensors config.json v2/speech_to_text.safetensors v2/language_model.safetensors v2/words.txt v2/config.json --local-dir weights
streamlit run v2/app.py
```

Then open http://127.0.0.1:8504 in a browser such as Edge or Chrome, and allow microphone access when asked. Editor previews, such as the one in VS Code, cannot use the microphone. `streamlit run app.py` opens the version 1 app, after downloading its files (`speech_to_text.safetensors` and `language_model.safetensors`) the same way. Newly trained models also work: put the `.pt` files the notebooks save in `weights/` (version 1) or `weights/v2/` (version 2).

The 35 words are the digits *zero* to *nine*, the commands *yes*, *no*, *up*, *down*, *left*, *right*, *on*, *off*, *stop*, *go*, *forward*, *backward*, *follow* and *learn*, and 11 other words such as *bed*, *bird*, *cat*, *dog*, *happy*, *house*, *tree*, *visual* and *wow*.

⏱️ On an ordinary laptop, one word takes 122 ms with S4D and 30 ms with the Mamba-2-style SSM. Version 2 transcribes 10 seconds of speech in about 0.23 seconds with plain decoding, and in about 1.6 seconds with the word list and the language model.

## 🪜 Which version to choose

| Version | Folder | Best for |
|---|---|---|
| ⭐ Version 2 | `v2/` | Transcribing English speech in real words and likely sentences, more accurately and faster on a laptop than version 1. The recommended version |
| Version 1 | the root folder | A quick first look at how a state space model turns speech into text, letter by letter, trained in about 100 minutes on one free GPU |

The speech-to-text files in the root folder are version 1, kept as the simplest starting point. The keyword spotter has one version, also in the root folder.

## 📓 Train the models

**Version 2 on Kaggle** (two free T4 GPUs):

1. On [Kaggle](https://www.kaggle.com), create a notebook, choose *File → Import Notebook* and pick `v2/speech_to_text_v2.ipynb`.
2. Add a LibriSpeech dataset with all seven parts as input. The notebook finds the folders by name, and without one it downloads the parts.
3. In the settings, choose *Accelerator: GPU T4 x2* and turn *Internet* on.
4. Choose *Save Version → Save & Run All*. For a quick test of every cell first, select `QUICK_CHECK` in the Settings cell.
5. For the language model, import `v2/language_model_v2.ipynb` the same way and add the speech notebook's output as an input.

| Notebook | Data | Time on two T4 GPUs |
|---|---|---|
| `v2/speech_to_text_v2.ipynb` | LibriSpeech, all 961 training hours (about 60 GB) | 9.1 h of training, 9.2 h in all |
| `v2/language_model_v2.ipynb` | LibriSpeech language-model text (1.5 GB) | 3.5 h of training, 5.4 h in all, including reading the text and tuning and testing the decoding |

Training stops by itself before Kaggle's 12-hour limit and saves its progress every 20 minutes.

**Keyword spotting and version 1 on Colab** (one free T4 GPU):

1. Open [Google Colab](https://colab.research.google.com), choose *File → Upload notebook* and pick a notebook.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all*. For a quick test of every cell first, select `QUICK_CHECK` in the Settings cell.

| Notebook | Dataset | Training time on a T4 GPU |
|---|---|---|
| `keyword_spotting.ipynb` | Speech Commands (2.4 GB) | About 2 h 10 min for both models, 25 epochs each |
| `speech_to_text.ipynb` | LibriSpeech (7.1 GB) | About 1 h 40 min, 15 epochs |
| `language_model.ipynb` | LibriSpeech language-model text (1.5 GB) | 45 min of training, then about 40 min to tune and test the decoding |

Downloading and loading the data adds about 1 minute for Speech Commands, 6 minutes for LibriSpeech and 14 minutes for the language-model text, which is saved to Google Drive so it is downloaded only once. Progress is saved regularly, to Google Drive when connected. After a disconnect, *Run all* continues where training stopped.

## 📊 Results

**Keyword spotting:** the official Speech Commands v0.02 test set, 11,005 recordings. Guessing would be right about 3% of the time.

| Model | Parameters | Test accuracy | Training on a T4 GPU | One word on a laptop |
|---|---|---|---|---|
| S4D | 1.21M | 95.5% | 44.6 min | 122 ms |
| Mamba-2-style SSM | 1.33M | 96.3% | 82.6 min | 30 ms |

The Mamba-2-style SSM learned faster and ended 0.8 points ahead, but took almost twice as long to train. Its most frequent mistakes are similar-sounding words: *tree* as *three*, *up* as *off*, *forward* as *four* and *learn* as *left*.

**Speech to text, version 2:** LibriSpeech test-clean, 2,620 recordings (5.4 hours) by 40 speakers, and test-other, 2,939 harder recordings (5.3 hours) by 33 speakers. Trained for 9.1 hours on 961 hours of speech by 2,338 speakers.

| Decoding | test-clean CER / WER | test-other CER / WER |
|---|---|---|
| The most likely piece at each step | 3.7% / 9.7% | 10.7% / 22.7% |
| Beam search with the word list | 3.3% / 8.4% | 10.2% / 21.2% |
| Beam search with the word list and the language model | 2.9% / 5.6% | 9.4% / 14.8% |

The language model's weight in the decoding was chosen on 200 separate dev-clean recordings, then measured once on the test sets. Version 1's results are in [VERSIONS.md](VERSIONS.md).

```
correct:              you will allow me to suggest said he that that is a matter of opinion
speech model alone:   you allow me to suggest said he but that is a matter of opinion
with both:            you will allow me to suggest said he but that is a matter of opinion
```

A rare name or rare word outside the word list is written as the closest listed word: *hester prynne* became *hester prime*, and *frontispiece* became *front piece*.

**In everyday use:** the test recordings are clear and carefully read. Version 1 on a laptop microphone gave readable text but sometimes split running speech in the wrong place: *good morning, have a nice day* came out as *good morning are an ice day*. Version 2 was built to address exactly this, with real words only, marked word starts, rough practice audio and nine times as many speakers. Clear speech in a quiet room gives results closest to the test results.

## 🎯 Scope

This is a from-scratch study of SSMs for speech: two designs built from their papers, checked against step-by-step versions of their equations, trained on free GPUs, and measured on unseen speakers. Training saves its progress regularly and resumes after an interruption. Speech to text version 2 reaches a 5.6% word error rate on LibriSpeech test-clean with 36.6M parameters (26.6M for the speech model and 10.0M for the language model) and 961 hours of training audio.

Its scope follows from deliberate choices:

- 🖥️ **Compute:** free GPUs only, one Colab T4 for version 1 and two Kaggle T4s for version 2, so anyone can reproduce every result at no cost.
- 📚 **Data:** LibriSpeech only, English read aloud from audiobooks by 2,338 speakers. Version 1 used its 100-hour part, sized to the free Colab runtime's 12.7 GB of memory. Version 2 reads all 961 hours from disk while training. Clear, read English is where the models are at their best.
- 💬 **A compact language model:** 10.0M parameters trained for 3.5 hours on 40.4 million sentences of books. It learned spelling and common word patterns, and results are reported with and without it.
- 🔤 **Output:** lowercase text without punctuation, in the style of the LibriSpeech transcripts.
- 🎙️ **Keywords:** the keyword models match each recording to the closest of the 35 words.
- ⏱️ **Timing:** the models read each recording both forward and backward for higher accuracy, so the text appears once the recording ends.

This repository is a transparent, verified and measured implementation of SSMs for speech that others can study, reproduce and build on.

## 📁 Files

| File | What it is |
|---|---|
| 📓&nbsp;`keyword_spotting.ipynb` | Colab notebook that trains and compares the two keyword models, with the outputs of a T4 GPU run |
| 📓&nbsp;`speech_to_text.ipynb` | Colab notebook that trains the speech-to-text model, with the outputs of a T4 GPU run |
| 📓&nbsp;`language_model.ipynb` | Colab notebook that trains the language model and measures it in decoding, with the outputs of a T4 GPU run |
| 📓&nbsp;`v2/speech_to_text_v2.ipynb` | Kaggle notebook that trains the version 2 speech-to-text model on two T4 GPUs |
| 📓&nbsp;`v2/language_model_v2.ipynb` | Kaggle notebook that trains the version 2 language model, builds the word list and measures all three ways of decoding |
| 📘&nbsp;`DETAILS.md` | How the models, the training, the measurements and the app work |
| 🆚&nbsp;`VERSIONS.md` | Version 1 and version 2 compared side by side |
| 📜&nbsp;`REFERENCES.md` | Acknowledgments for the datasets and libraries, and the papers behind the methods |
| 🖥️&nbsp;`app.py`, `v2/app.py` | The Streamlit app, version 1 and version 2 |
| 🧩&nbsp;`ssm_speech.py` | The models, audio features and error rates, shared by the notebooks and the app |
| 🧩&nbsp;`ssm_language_model.py` | The language model and the beam search that uses it |
| 🧩&nbsp;`v2/ssm_speech_v2.py` | Version 2: pieces of words, rough practice audio, the word list and its beam search |
| 📦&nbsp;`requirements.txt` | The libraries the app needs |
| 🔒&nbsp;`.streamlit/config.toml` | Keeps the app reachable only from the computer it runs on, and opens it in dark mode |
| 🖼️&nbsp;`images/` | Two diagrams of how the models work, the training curves of both versions, and four screenshots of the app for DETAILS.md |

The datasets and the language-model text are downloaded at run time, and the trained models are on Hugging Face, so none of them is stored in this repository.

## ⚖️ License

MIT: see [LICENSE](LICENSE).

Datasets, models and libraries by other authors are acknowledged in [REFERENCES.md](REFERENCES.md).

## 🔗 Related projects

- [📖🖋️ C-Caption Transformer](https://github.com/laurelthejas/c-caption-transformer): a decoder-only transformer built and trained from scratch that writes short C programs from English captions with a plan and an explanation, explains code, answers questions about C and fixes code that does not build.
- [🎨 Diffusion Models: Image Generation and Captioning](https://github.com/laurelthejas/diffusion-models-image-generation-and-captioning): fine-tunes Stable Diffusion for text-to-image and image-to-image, and trains a text-to-image diffusion model from scratch on Fashion-MNIST.
- [🧩 Autoencoders: Feature Extraction, Colorization, Enhancement and Background Removal](https://github.com/laurelthejas/autoencoders-recognize-colorize-enhance-segment): four image autoencoders trained from scratch: three on CIFAR-10, which recognize objects and find similar images, add color to grayscale images, and remove noise and blur, and a fourth that removes the background from images.
- [🧭 Travel Guide Assistant: RAG vs GraphRAG vs Agentic RAG](https://github.com/laurelthejas/travel-guide-assistant): answers questions about 10 city travel guides with RAG, GraphRAG and Agentic RAG side by side, and offers them through an MCP server and a browser agent, all running locally on a laptop CPU.
