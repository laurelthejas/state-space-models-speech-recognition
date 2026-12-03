# 🎙️ State Space Models for Speech: Keyword Spotting and Speech to Text

Speech recognition with state space models (SSMs): neural networks that read audio step by step while carrying a fixed-size memory, their state. Three models, written in PyTorch and trained from scratch on a free Colab T4 GPU, with no pretrained speech model.

| Task | Input → output | Model | Parameters | Test result |
|---|---|---|---|---|
| 🎙️ Keyword spotting | 1 second of audio → 1 of 35 words | S4D | 1.21M | 95.5% accuracy |
| | | Mamba-2-style SSM | 1.33M | 96.3% accuracy |
| 📝 Speech to text | English speech → text | Mamba-2-style SSM | 6.92M | 7.9% CER, 24.9% WER |

Results are on speakers not heard in training: 11,005 Speech Commands and 2,620 LibriSpeech recordings. CER and WER are the character and word error rates; lower is better.

**How the two SSMs differ**

- **S4D** (Gu et al., 2022) updates its state the same way at every step, so it can process a whole recording at once.
- **The Mamba-2-style SSM** (Dao and Gu, 2024) decides at every step, from the sound itself, what to keep and what to take in. It follows the Mamba-2 paper but is written from scratch, without the `mamba-ssm` package, and is checked against a step-by-step version of its equations.

📘 [DETAILS.md](DETAILS.md) explains how everything works, step by step. 🤗 The trained models are on [Hugging Face](https://huggingface.co/laurelthejas/state-space-models-speech-recognition).

## 🖥️ Try the app

The app runs the trained models on your own computer; no GPU is needed. Record with your microphone or upload a WAV file.

- 🎙️ **Keyword spotting:** say one or more of the 35 words with a short pause between them. Both models answer for each word.
- 📝 **Speech to text:** transcribes up to 30 seconds of English speech.

```
git clone https://github.com/laurelthejas/state-space-models-speech-recognition.git
cd state-space-models-speech-recognition
python -m venv .venv
.venv\Scripts\activate          (macOS or Linux: source .venv/bin/activate)
pip install -r requirements.txt huggingface_hub
hf download laurelthejas/state-space-models-speech-recognition keyword_s4d.safetensors keyword_mamba2.safetensors speech_to_text.safetensors config.json --local-dir weights
streamlit run app.py
```

Then open http://127.0.0.1:8504 in a browser such as Edge or Chrome, and allow microphone access when asked. Editor previews, such as the one in VS Code, cannot use the microphone. Models you train yourself also work: put `keyword_ssm.pt` and `speech_to_text_ssm.pt` in `weights/`.

The 35 words are the digits *zero* to *nine*, the commands *yes*, *no*, *up*, *down*, *left*, *right*, *on*, *off*, *stop*, *go*, *forward*, *backward*, *follow* and *learn*, and 11 other words such as *bed*, *bird*, *cat*, *dog*, *happy*, *house*, *tree*, *visual* and *wow*.

⏱️ On an ordinary laptop, one word takes 122 ms with S4D and 30 ms with the Mamba-2-style SSM, and transcription about 10 ms per second of speech.

## 📓 Train the models

1. Open [Google Colab](https://colab.research.google.com), choose *File → Upload notebook* and pick a notebook.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all*. For a quick test of every cell first, select `QUICK_CHECK` in the Settings cell.

| Notebook | Dataset | Training time on a T4 GPU |
|---|---|---|
| `keyword_spotting.ipynb` | Speech Commands (2.4 GB) | About 2 h 10 min for both models, 25 epochs each |
| `speech_to_text.ipynb` | LibriSpeech (7.1 GB) | About 1 h 40 min, 15 epochs |

Downloading and loading the data adds about 1 minute for Speech Commands and 6 minutes for LibriSpeech. Progress is saved after every epoch, to Google Drive when connected; after a disconnect, *Run all* continues where training stopped.

## 📊 Results

**Keyword spotting:** the official Speech Commands v0.02 test set, 11,005 recordings. Guessing would be right about 3% of the time.

| Model | Parameters | Test accuracy | Training on a T4 GPU | One word on a laptop |
|---|---|---|---|---|
| S4D | 1.21M | 95.5% | 44.6 min | 122 ms |
| Mamba-2-style SSM | 1.33M | 96.3% | 82.6 min | 30 ms |

The Mamba-2-style SSM learned faster and ended 0.8 points ahead, but took almost twice as long to train. Its most frequent mistakes are similar-sounding words: *tree* as *three*, *up* as *off*, *forward* as *four* and *learn* as *left*.

**Speech to text:** LibriSpeech test-clean, 2,620 recordings (5.4 hours) by 40 speakers. Trained for 99.9 minutes on 100.7 hours of speech.

| Character error rate | Word error rate |
|---|---|
| 7.9% | 24.9% |

Most remaining errors are spellings that sound right:

```
correct:     to the fervent latter day saint a temple is not simply a church building
transcribed: to the fervant latterday saint at temple is not simbly a church building
```

**In everyday use:** the test recordings are clean and carefully read, so these are best-case figures. Keyword spotting works well when words are spoken clearly with short pauses. Speech to text on a laptop microphone gives readable but misspelled text: a quick *good morning everyone* came out as *s good moning yevreryon*.

## 🎯 Scope and limitations

This project is a from-scratch study of SSMs for speech: two designs built from their papers, checked against step-by-step versions of their equations, trained in under four hours on a free GPU, and measured on unseen speakers. Training saves its progress every epoch and resumes exactly after an interruption. The speech-to-text model reaches a 7.9% character error rate with under one fifth of the parameters of the smallest Whisper model and less than 0.02% of Whisper's training data.

The models are deliberately compact, not general-purpose recognizers trained at large scale:

| | This project | Large-scale systems such as Whisper |
|---|---|---|
| 📚 Training data | 100.7 hours of read audiobooks, 251 speakers | 680,000 hours with many voices, accents, languages and microphones |
| 🧠 Model size | 6.92M parameters | 39M to 1.55B parameters |
| ✍️ Spelling | Letter by letter, no language model | A language model corrects most misspellings |
| 🔤 Output | Lowercase letters | Punctuation, capital letters and numbers |
| 🎙️ Other words | Keyword models always pick one of the 35 words | Wake-word systems reject other words and noise |
| ⏱️ Timing | Answers after the recording ends | Many transcribe while you speak |

These follow from deliberate choices:

- 🖥️ **Compute:** one free Colab T4 GPU, so anyone can reproduce every result at no cost.
- 📚 **Data:** the 100-hour part of LibriSpeech's 960 hours, sized to the free runtime's 12.7 GB of memory.
- 💬 **No language model:** the results show what the SSM learned from sound alone, which is why similar-sounding words can be confused.
- 🌍 **Language:** English read aloud from audiobooks.

For dependable transcription in real applications, an established system such as Whisper or a cloud speech service is the right tool. This repository is a transparent, verified and measured implementation of SSMs for speech that others can study, reproduce and build on.

## 📁 Files

| File | What it is |
|---|---|
| 📓&nbsp;`keyword_spotting.ipynb` | Colab notebook that trains and compares the two keyword models, with the outputs of a T4 GPU run |
| 📓&nbsp;`speech_to_text.ipynb` | Colab notebook that trains the speech-to-text model, with the outputs of a T4 GPU run |
| 📘&nbsp;`DETAILS.md` | How the models, the training, the measurements and the app work |
| 🖥️&nbsp;`app.py` | The Streamlit app |
| 🧩&nbsp;`ssm_speech.py` | The models, audio features and error rates, shared by the notebooks and the app |
| 📦&nbsp;`requirements.txt` | The libraries the app needs |
| 🔒&nbsp;`.streamlit/config.toml` | Keeps the app reachable only from your own computer |
| 🖼️&nbsp;`assets/` | A screenshot of the app for DETAILS.md |

The datasets are downloaded at run time, and the trained models are on Hugging Face, so neither is stored in this repository.

## ⚖️ License

MIT: see [LICENSE](LICENSE). Both datasets are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): [Speech Commands v0.02](https://arxiv.org/abs/1804.03209) by Pete Warden (Warden, 2018), and [LibriSpeech](https://www.openslr.org/12) by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur (Panayotov et al., 2015). They are downloaded at run time, LibriSpeech from a [Hugging Face copy](https://huggingface.co/datasets/k2-fsa/LibriSpeech) with [OpenSLR](https://www.openslr.org/12) as the fallback. The screenshot in DETAILS.md shows the transcription of one LibriSpeech test recording. PyTorch, NumPy, SciPy, matplotlib, soundfile and Streamlit keep their own licenses.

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
