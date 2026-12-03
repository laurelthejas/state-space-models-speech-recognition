# 🎙️ State Space Models for Speech: Keyword Spotting and Speech to Text

Speech recognition built on state space models (SSMs): neural networks that read audio step by step while carrying a fixed-size memory, their state, which keeps them efficient on long recordings. Two tasks and three models, written in PyTorch and trained from scratch in Google Colab on a T4 GPU, without any pretrained speech model.

| Task | Input → output | Model | Result on speakers not heard in training |
|---|---|---|---|
| 🎙️ Keyword spotting | 1 second of audio → one of 35 words | S4D (1.21M parameters) and a Mamba-2-style SSM (1.33M), compared side by side | 95.5% (S4D) and 96.3% (Mamba-2-style) of 11,005 test recordings recognized correctly |
| 📝 Speech to text | English speech → text, letter by letter | Mamba-2-style SSM (6.92M parameters), trained on 100 hours of speech | 7.9% character error rate and 24.9% word error rate on 2,620 LibriSpeech test recordings |

The two SSMs differ in one main way:

- **S4D** (Gu et al., 2022) updates its state the same way at every step, whatever the input. This lets it process a whole recording at once, as a single filter.
- **The Mamba-2-style SSM** (Dao and Gu, 2024) is *selective*: it decides from the input at every step how much to keep and how much to take in, so it can hold its state through silence and react at the start of a word.

> 🌱 NOTE: "Mamba-2-style" means the model follows the Mamba-2 paper but is written from scratch in PyTorch, rather than using the official `mamba-ssm` package, which is hard to install on Colab. Its output is checked against a step-by-step version of the same equations (see [DETAILS.md](DETAILS.md)).

> ☁️ Google Colab provides the GPU. Google Drive, if connected, keeps a copy of the trained models and of the training progress.

> 📘 [DETAILS.md](DETAILS.md) explains how the models work, how they are trained and how the results are measured.

> 🤗 The trained models are on Hugging Face: [laurelthejas/state-space-models-speech-recognition](https://huggingface.co/laurelthejas/state-space-models-speech-recognition), in safetensors format.

## 📁 Files

| File | What it is |
|---|---|
| 📓&nbsp;`keyword_spotting.ipynb` | Colab notebook: trains and compares the two keyword models, with the outputs of a T4 run |
| 📓&nbsp;`speech_to_text.ipynb` | Colab notebook: trains the speech-to-text model, with the outputs of a T4 run |
| 📘&nbsp;`DETAILS.md` | How the models, the training, the measurements and the app work |
| 🖥️&nbsp;`app.py` | A Streamlit app to try the trained models on your own computer, with your microphone or WAV files |
| 🧩&nbsp;`ssm_speech.py` | The models, audio features and error rates, shared by both notebooks and the app |
| 📦&nbsp;`requirements.txt` | The libraries the app needs |
| 🔒&nbsp;`.streamlit/config.toml` | Keeps the app reachable only from your own computer |
| 🖼️&nbsp;`assets/` | A screenshot of the app for DETAILS.md |

The datasets are downloaded at run time. The trained models are published on Hugging Face rather than stored in this repository; the notebooks save the models they train to Colab and Google Drive.

## 🚀 Run it

1. 📓 Open [Google Colab](https://colab.research.google.com), choose *File → Upload notebook* and pick one of the two notebooks.
2. ⚙️ Choose *Runtime → Change runtime type → T4 GPU*.
3. ▶️ Choose *Runtime → Run all*. Select `QUICK_CHECK` in the Settings cell first for a test of every cell in a few minutes, with poor results.

⏱️ Measured on a T4:

| Notebook | Dataset | Training time |
|---|---|---|
| `keyword_spotting.ipynb` | Speech Commands (2.4 GB) | About 2 hours 10 minutes for both models (25 epochs each) |
| `speech_to_text.ipynb` | LibriSpeech (7.1 GB) | About 1 hour 40 minutes (15 epochs) |

Downloading and loading the data took about 1 minute for Speech Commands and 6 minutes for LibriSpeech.

💾 Both notebooks save their progress after every epoch. If Colab disconnects, reconnect and choose *Run all* again: training continues after the last finished epoch.

## 🖥️ Use the app

The app runs the trained models on your own computer, on a CPU or a GPU. Record from your microphone or upload a WAV file.

| Capability | What it shows |
|---|---|
| 🎙️ Keyword spotting | The word each model heard, with its confidence. Say one or more of the 35 words with a short pause between them: the app finds each word and both models answer for each one |
| 📝 Speech to text | The transcription of up to 30 seconds of English speech |

1. 📥 Get the code and install the libraries:
   ```
   git clone https://github.com/laurelthejas/state-space-models-speech-recognition.git
   cd state-space-models-speech-recognition
   python -m venv .venv
   .venv\Scripts\activate          (macOS or Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. 💾 Download the trained models from [Hugging Face](https://huggingface.co/laurelthejas/state-space-models-speech-recognition) into the `weights/` folder, which is ignored by git:
   ```
   pip install huggingface_hub
   hf download laurelthejas/state-space-models-speech-recognition keyword_s4d.safetensors keyword_mamba2.safetensors speech_to_text.safetensors config.json --local-dir weights
   ```
   Models you train yourself also work: save `keyword_ssm.pt` and `speech_to_text_ssm.pt` from `MyDrive/ssm_speech/` in Google Drive to `weights/`, and the app uses them instead.
3. ▶️ Run `streamlit run app.py` and open http://127.0.0.1:8504 in a browser such as Edge or Chrome. Allow microphone access when the browser asks. Editor previews, such as the one in VS Code, cannot use the microphone.

The 35 words are the digits *zero* to *nine*, the commands *yes*, *no*, *up*, *down*, *left*, *right*, *on*, *off*, *stop*, *go*, *forward*, *backward*, *follow* and *learn*, and 11 other words such as *bed*, *bird*, *cat*, *dog*, *happy*, *house*, *tree*, *visual* and *wow*.

⏱️ On a laptop CPU, recognizing one word took 122 milliseconds with S4D and 30 milliseconds with the Mamba-2-style SSM. Transcription took about 10 milliseconds per second of speech.

## 📊 Results

**Keyword spotting.** Measured on the official test set of Speech Commands v0.02: 11,005 recordings by speakers who are not in the training set. With 35 words, guessing would be right about 3% of the time.

| Model | Parameters | Test accuracy | Training on a T4 | One word on a laptop CPU |
|---|---|---|---|---|
| S4D | 1.21M | 95.5% | 44.6 min | 122 ms |
| Mamba-2-style SSM | 1.33M | 96.3% | 82.6 min | 30 ms |

The Mamba-2-style SSM learned faster at first and ended 0.8 points ahead, but took almost twice as long to train. Its most frequent mistakes are between similar-sounding words: *tree* heard as *three* (14 times), *up* as *off* (9), *forward* as *four* (8) and *learn* as *left* (8).

**Speech to text.** Measured on LibriSpeech test-clean: 2,620 recordings (5.4 hours) by 40 speakers who are not in the training set.

| Measurement | Result |
|---|---|
| Character error rate (CER) | 7.9% |
| Word error rate (WER) | 24.9% |
| Training on a T4 | 99.9 min (15 epochs over 100.7 hours of speech) |

The error rate is the number of letters (or words) that must be added, removed or changed to turn the transcription into the correct text, divided by the length of the correct text. Lower is better. Most remaining errors are spellings that sound right, as in this test recording:

```
correct:     to the fervent latter day saint a temple is not simply a church building
transcribed: to the fervant latterday saint at temple is not simbly a church building
```

**In everyday use.** The test sets are clean, carefully read recordings, so the numbers above are best-case figures. Speaking into a laptop microphone in the app gives a more practical picture:

- 🎙️ Keyword spotting works well when the words are spoken clearly with short pauses between them, but noise or a word outside the 35 is still answered with one of the 35 words.
- 📝 Speech to text is noticeably less accurate on casual speech, unfamiliar accents and laptop microphones, and usually produces readable but misspelled text. For example, a quick greeting, *good morning everyone*, recorded on a laptop came out as *s good moning yevreryon*. Spelling correction with a word list or a language model, training with background noise, and more varied training data (such as the 360-hour LibriSpeech set) would each help.

## 🎯 Scope and limitations

This project is a from-scratch study of state space models for speech: two SSM designs built from their papers, checked against step-by-step versions of their equations, trained from random weights in under four hours on one free GPU, and compared on speakers they have never heard, with every result measured and reproducible. Training saves its progress every epoch and resumes exactly after an interruption. Within that budget the results hold up well: the speech-to-text model reaches a 7.9% character error rate with under one fifth of the parameters of the smallest Whisper model and less than 0.02% of Whisper's training data.

The models are deliberately compact, not general-purpose speech recognizers trained at large scale, and the differences are worth knowing:

| | This project | Large-scale general-purpose systems |
|---|---|---|
| 📚 Training data | 100.7 hours of read audiobooks by 251 speakers | Far larger and more varied: Whisper (Radford et al., 2023) learned from 680,000 hours covering many speakers, accents, languages, microphones and noise conditions |
| 🧠 Model size | 6.92M parameters for speech to text | From tens of millions to over a billion parameters (Whisper: 39M to 1.55B) |
| ✍️ Spelling | Letter by letter, with no dictionary or language model | A learned vocabulary and language model correct most misspellings |
| 🔤 Output | Lowercase letters, spaces and apostrophes | Punctuation, capital letters and numbers |
| 🎙️ Keyword spotting | Always answers with one of the 35 words | Wake-word systems also reject other words and background noise |
| ⏱️ Timing | Reads each recording forward and backward, so it answers after the recording ends | Many systems transcribe while you speak |

The scope follows from deliberate choices:

- 🖥️ **Compute:** everything trains on one free Colab T4 GPU, so anyone can reproduce every result at no cost.
- 📚 **Data:** speech to text uses the 100-hour part of LibriSpeech's 960 hours, sized to the free runtime's 12.7 GB of memory and to train in under two hours.
- 💬 **Language understanding:** no language model is added, so the results show what the SSM itself learned from sound. It maps sounds to letters without knowing words or meaning, which is why similar-sounding words can be confused.
- 🌍 **Language:** English only, read aloud from audiobooks.

For applications that need dependable transcription across many voices, accents and recording conditions, an established system such as Whisper or a cloud speech service is the right tool. This repository serves a different purpose: a transparent, verified and measured implementation of SSMs for speech that others can study, reproduce and build on.

## ⚖️ License

MIT: see [LICENSE](LICENSE). [Speech Commands v0.02](https://arxiv.org/abs/1804.03209) by Pete Warden (Warden, 2018) and [LibriSpeech](https://www.openslr.org/12) by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur (Panayotov et al., 2015) are both released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are downloaded at run time, LibriSpeech from a [Hugging Face copy](https://huggingface.co/datasets/k2-fsa/LibriSpeech) of the original files with [OpenSLR](https://www.openslr.org/12) as the fallback, and are not stored in this repository; the app screenshot in DETAILS.md shows the transcription of one LibriSpeech test recording. PyTorch, NumPy, SciPy, matplotlib, soundfile and Streamlit keep their own licenses.

## 📚 References

- Albert Gu, Ankit Gupta, Karan Goel and Christopher Ré. *On the Parameterization and Initialization of Diagonal State Space Models.* NeurIPS 2022. The S4D model.
- Tri Dao and Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality.* ICML 2024. Mamba-2 and its SSD algorithm.
- Pete Warden. *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition.* arXiv:1804.03209, 2018.
- Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur. *Librispeech: An ASR Corpus Based on Public Domain Audio Books.* ICASSP 2015.
- Alex Graves, Santiago Fernández, Faustino Gomez and Jürgen Schmidhuber. *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* ICML 2006. The CTC training used for speech to text.
- Daniel S. Park, William Chan, Yu Zhang, Chung-Cheng Chiu, Barret Zoph, Ekin D. Cubuk and Quoc V. Le. *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech 2019.
- Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey and Ilya Sutskever. *Robust Speech Recognition via Large-Scale Weak Supervision.* ICML 2023. Whisper, used above as a point of comparison.

## 🔗 Related projects

- [📖🖋️ C-Caption Transformer](https://github.com/laurelthejas/c-caption-transformer): a decoder-only transformer built and trained from scratch that writes short C programs from English captions, with a plan and an explanation.
- [🎨 Diffusion Models: Image Generation and Captioning](https://github.com/laurelthejas/diffusion-models-image-generation-and-captioning): fine-tunes Stable Diffusion for text-to-image and image-to-image, and trains a text-to-image diffusion model from scratch on Fashion-MNIST.
- [🧩 Autoencoders: Feature Extraction, Colorization and Enhancement](https://github.com/laurelthejas/autoencoders-recognize-colorize-enhance): three image autoencoders trained from scratch on CIFAR-10, which recognize objects and find similar images, add color to grayscale images, and remove noise and blur.
- [🧭 Travel Guide Assistant: RAG vs GraphRAG vs Agentic RAG](https://github.com/laurelthejas/travel-guide-assistant): answers questions about 10 city travel guides in three different ways, side by side, running locally on a laptop CPU.
