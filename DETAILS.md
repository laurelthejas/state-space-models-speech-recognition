# 🎙️ How the State Space Speech Models Work

This page explains the models in `keyword_spotting.ipynb` and `speech_to_text.ipynb`, how they are trained and how the results are measured. Steps 1 to 5 follow version 1, and [🚀 Version 2](#-version-2), the recommended version, covers what version 2 changes: pieces of words instead of letters, 961 hours of training audio and a word list. [VERSIONS.md](VERSIONS.md) compares the two side by side. For setup steps, see the [README](README.md).

## 🧭 Overview

![Inference: the recording becomes a spectrogram (step 1), SSM layers read it in order (steps 2 and 3), and scores become a word or text, with an SSM language model fixing the spelling (step 4). Training: the model predicts scores, the loss compares them with the labels, and its weights are adjusted by a small step, over many epochs (step 5).](images/ssm_inside.svg)

1. 🔊 **Sound becomes a picture.** The recording is turned into a spectrogram: 100 snapshots per second, each showing how much energy the sound has at each pitch. Different speech sounds leave different patterns, much like fingerprints.
2. 🔁 **SSM layers read the picture in order.** The neural network is a stack of layers, each holding numbers learned in training. Its core layers are state space models: they move through the snapshots one by one and keep a running summary, the state, of what they have heard so far. Reading forward and backward lets every moment use what comes before and after it.
3. 🎚️ **Mamba chooses what to remember.** S4D updates its summary the same way at every step. The Mamba-2-style SSM decides at each step, from the sound itself, how much to keep and how much to take in, so it can hold on through a pause and react at the start of a new sound.
4. 🏁 **Scores become an answer.** For keyword spotting, the network gives one score per word for the whole second, and the highest score wins. For speech to text, it gives a score for every letter at every 40 ms step, and the most likely letters, joined together, become the text. A separate language model, trained on English text, helps choose between similar-sounding spellings.
5. 📚 **The network learns from examples.** Nobody writes rules for which sound is which letter. Training shows the network tens of thousands of recordings with their correct answers, and after each batch adjusts its numbers slightly so the correct answer becomes more likely. Over many passes through the data, it learns which sound patterns belong to which words and letters.

The sections below follow the same five steps, then cover how the results are measured, the app, version 2 and the scope.

## 🧠 The basics

### 🧮 A neural network

A neural network is a stack of layers. Each layer takes a list of numbers, multiplies it by its own numbers (the weights), adds them up and passes the result on. The weights start random, and training sets them. The version 1 speech-to-text network has 6.92 million weights, and version 2 has 26.6 million.

### 🛠️ An SSM layer in a few lines of PyTorch

The heart of every model here is the update from Step 2: a state that keeps part of itself and takes in the new sound at every step. A tiny version, written for this page:

```python
import torch
import torch.nn as nn


class TinySSM(nn.Module):
    """h(t) = a · h(t−1) + b · x(t) and y(t) = c · h(t), with a learned rate of fading for every state."""

    def __init__(self, dim, states=16):
        super().__init__()
        self.keep = nn.Parameter(torch.randn(dim, states))       # becomes a, between 0 and 1
        self.b = nn.Parameter(torch.randn(dim, states) * 0.1)
        self.c = nn.Parameter(torch.randn(dim, states) * 0.1)

    def forward(self, x):                                        # x: batch x steps x dim
        a = torch.sigmoid(self.keep)                             # how much of the state is kept
        h = x.new_zeros(x.shape[0], *a.shape)
        outputs = []
        for t in range(x.shape[1]):                              # one step at a time
            h = a * h + self.b * x[:, t, :, None]
            outputs.append((h * self.c).sum(-1))
        return torch.stack(outputs, dim=1)                       # batch x steps x dim


layer = TinySSM(dim=80)
y = layer(torch.randn(2, 100, 80))       # 2 recordings, 100 snapshots, 80 pitch bands -> the same shape
```

The real layers in `ssm_speech.py` follow the same idea. S4D computes the whole loop at once as one filter (Step 2), and the Mamba-2-style layer computes *a*, *b* and *c* from the sound at every step and works in chunks, so the GPU is not held up by a slow loop (Step 3).

### ↩️ Backpropagation: how the weights learn

Each training step answers a batch, measures how wrong the answers are (the loss) and then works backward through every layer to find how much each weight added to the error. Every weight then moves a small step in the direction that lowers the error. The core of a speech-to-text step, shortened:

```python
log_probs, lengths = model(waves)                        # 1. scores for every 40 ms step
loss = F.ctc_loss(log_probs.transpose(0, 1), targets,    # 2. how wrong, over every way the text
                  lengths, target_lengths)               #    could be spread over the steps
optimizer.zero_grad()
loss.backward()                                          # 3. each weight's share of the error
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  #    no single step may be too large
optimizer.step()                                         # 4. every weight moves a small step
schedule.step()                                          #    the step size follows its schedule
```

### 🪜 SGD, Adam and AdamW

- **SGD** moves every weight by the same fixed fraction of its share of the error.
- **Adam** gives every weight its own step size, from how large and how steady its recent changes were, so rarely used weights still learn.
- **AdamW** is Adam that also pulls every weight slightly toward zero at each step (weight decay), which keeps the network from leaning on a few very large weights.

All models here use AdamW. The speech models start with a small step size, raise it over the first part of training and then lower it until the end (a one-cycle schedule). The language models warm up quickly and then lower the step size along a smooth curve.

### 🛡️ Less overfitting

Overfitting means memorizing the training recordings instead of learning the sounds of speech. These measures teach the models the sounds themselves, so they carry over to speakers never heard in training:

| | Measure | What it does | Used in |
|---|---|---|---|
| 🌫️ | SpecAugment | Blanks out two random stretches of time and two random bands of pitch, so no single moment or pitch can be relied on | All speech models |
| ⏩ | Speed changes | Plays each training batch up to 10% faster or slower | Speech to text, both versions |
| 🌧️ | Rough audio | Muffled or thin sound, generated noise, mains hum and volume changes, each on a random half of the recordings | Speech to text, version 2 |
| 🔉 | Background noise | Mixes in the dataset's own noise recordings 80% of the time | Keyword spotting |
| 🔀 | Time shifts | Moves each word up to 0.1 seconds earlier or later | Keyword spotting |
| 💧 | Dropout | Switches off a random 10% of the values in each block during training (15% in the version 1 speech model) | All models |
| ⚖️ | Weight decay | Pulls every weight slightly toward zero at each step | All models |
| 🏷️ | Label smoothing | Puts about 90% of the target on the right word, so the model does not become overconfident | Keyword spotting |
| 🗣️ | Separate speakers | No speaker appears in more than one of training, validation and test | All speech models |
| 🔒 | Held-out sentences | Removes every sentence that also appears in a dev or test transcript from the language-model text | Language models |
| ⏹️ | Best checkpoint | Keeps the model that does best on validation recordings, not just the last one | All models |

## 🔊 Step 1: Sound becomes a picture

Both tasks start from a log-mel spectrogram, a picture of how much energy the sound has at each pitch over time:

- The audio is converted to 16,000 samples per second, in mono.
- Every 10 milliseconds, the last 25 milliseconds of sound are split into frequencies (40 bands for keyword spotting, 80 for speech to text).
- The bands are spaced on the mel scale, which follows how people hear pitch: finer at low pitches, coarser at high ones.
- The energies are put on a logarithmic scale, like decibels, and each band is normalized per recording, so loudness and microphone matter less.

![Step 1: a recording becomes 16 kHz mono, is cut into 25 ms slices every 10 ms, split into 40 or 80 mel bands, and put on a log scale and normalized: a spectrogram of 100 snapshots a second](images/step1_spectrogram.svg)

From `LogMel` in `ssm_speech.py`, in simplified form:

```python
spec = torch.stft(wave, 400, 160, window=window, return_complex=True).abs() ** 2   # 25 ms slices every 10 ms
mel = torch.log(mel_bank @ spec + 1e-6)                    # 40 or 80 pitch bands, on a log scale like decibels
mel = (mel - mel.mean(dim=time)) / mel.std(dim=time)       # each band normalized for this recording
```

The features are computed for each recording on its own. ✅ Checked in testing: neither SSM block changes its output for a clip when it is batched with longer clips (difference below 10⁻⁶).

## 🔁 Step 2: SSM layers read the picture in order

![Step 2: an SSM layer carries a state from snapshot to snapshot, and each state partly fades and takes in the new snapshot, reading forward and backward. For speech to text, the spectrogram passes two convolutions, from 100 to 25 steps a second, then 8 Mamba-2-style blocks, which give scores every 40 ms](images/step2_ssm_layers.svg)

### What a state space model does

An SSM layer reads the audio one step at a time, one step per 10 ms (keyword spotting) or 40 ms (speech to text), and carries a hidden state *h* from step to step. At each step, the state partly decays, takes in the new input *x*, and produces the output *y*:

```
h(t) = a(t) · h(t−1) + b(t) · x(t)        a(t) between 0 and 1: how much of the state is kept
y(t) = c(t) · h(t)
```

States whose *a* is close to 1 remember across the whole recording, while smaller values follow only the last few steps. The two SSMs differ in where *a*, *b* and *c* come from: fixed after training in S4D (below), computed from the input at every step in Mamba-2 (Step 3).

The same rule as a plain loop, one step at a time:

```python
h = torch.zeros(states)
for t in range(steps):              # one step every 10 or 40 ms
    h = a * h + b * x[t]            # keep part of the state, take in the new snapshot
    y[t] = (c * h).sum()            # read out what the state holds now
```

### How the layers are stacked

Each SSM layer sits inside a block, and the blocks are stacked, so deeper layers combine short sound patterns into whole words. Every SSM reads the recording forward and backward, so every step can use both what came before and what comes after.

```python
y = forward_ssm(z) + backward_ssm(z.flip(1)).flip(1)     # read the recording forward, and backward
x = x + y                                                  # add the result to the block's input
```

- **Keyword spotting:** spectrogram → a linear layer to the model width → 6 SSM blocks. The widths are chosen so the two models are about the same size: 256 channels for S4D (1.21M parameters) and 128 for the Mamba-2-style SSM (1.33M parameters).
- **Speech to text:** spectrogram → two convolutions, each halving the number of steps, which turn 100 snapshots per second into 25 steps per second (one every 40 milliseconds) → 8 Mamba-2-style blocks, 256 channels wide. 6.92M parameters in total.

### S4D: the same update at every step

In S4D (Gu et al., 2022), *a*, *b* and *c* are learned during training but are the same for every input and every step. Each channel of the network has its own 64 states, each fading at its own rate: some forget within a few steps, others remember across the whole clip.

Because the rules never change, the layer's response can be worked out in advance as one fixed filter and applied to the whole clip at once, as a convolution, instead of stepping through it.

✅ Checked in testing: this gives the same output as a step-by-step version of the same equations (largest difference 2 × 10⁻⁷).

Each S4D block normalizes its input, runs S4D forward and backward over time, mixes the channels, and adds the result back to its input.

### SSMs and transformers in brief

Both are neural network layers that let each point in a sequence use information from other points. They differ in how:

| | Transformer (self-attention) | State space model (S4D, Mamba-2) |
|---|---|---|
| **How it uses the sequence** | Every position compares itself with every other position | A hidden state is carried through the sequence and updated at each step |
| **Cost as the sequence gets longer** | Grows with the square of the length | Grows roughly in proportion to the length |
| **Memory when producing output step by step** | Grows with the sequence | Fixed: one state per layer |
| **Strengths** | Exact recall of any earlier item, such as copying or looking something up | Long sequences, streaming and low memory, a natural fit for continuous signals such as audio |
| **Weaknesses** | Costly for very long inputs | Recalling one specific earlier item exactly is harder, which is why many recent models mix in a few attention layers |
| **Typical use today** | Most language, vision and speech models | Hybrid language models (such as Jamba, Granite 4.0 and Nemotron-H), real-time speech, long DNA sequences |

## 🎚️ Step 3: Mamba chooses what to remember

In Mamba-2 (Dao and Gu, 2024), *a*, *b* and *c* are computed from the input at every step. This is what *selective* means: the layer can, for example, keep its state almost unchanged through a pause and take in a lot at the start of a word.

![Step 3: S4D applies fixed rules, learned in training, as one filter over the whole clip. In Mamba-2, each snapshot decides how much to keep and take in, 8 heads each work at their own pace, and a gate decides how much of each head passes on](images/step3_mamba.svg)

The state is split into 8 heads that work side by side. At every step, each head decides from the current input how quickly to forget and how strongly to take in the new sound. A gate, also computed from the input, then controls how much of each head's output passes on.

From `Mamba2Mixer`, in simplified form:

```python
z, xbc, dt = torch.split(in_proj(u), sizes, dim=-1)   # gate, values and step size, all from the input
dt = F.softplus(dt + dt_bias)                         # small: keep the state, large: forget and take in more
a = -torch.exp(A_log) * dt                            # how fast each head's state fades at this step
y = ssd(x * dt, a, b, c, chunk=32)                    # the state space update, 32 steps at a time
y = norm(y * F.silu(z))                               # the gate decides how much passes on
```

Because *a* changes at every step, the layer cannot be one fixed filter like S4D. A plain step-by-step loop would be slow on a GPU, so the model uses Mamba-2's SSD algorithm:

- The clip is cut into chunks of 32 steps.
- Inside each chunk, all outputs are computed together as matrix products, which GPUs do quickly.
- Between chunks, only the state at the end of each chunk is passed on.

✅ Checked in testing: this gives the same output as the step-by-step loop (largest difference 4 × 10⁻⁶), also for clips whose length is not a multiple of 32.

The code is written from the paper in plain PyTorch, without the official `mamba-ssm` package, whose custom GPU code is faster but hard to install on Colab.

## 🏁 Step 4: Scores become an answer

![Step 4: for keyword spotting, the output is averaged over the second into 35 scores, and the highest wins. For speech to text, the best symbol at each step, h h _ e _ l l _ l o o _, is cleaned up into hello. With the language model, beam search keeps the 16 likeliest texts, ranked by sound and by the language model, turning night fall into nightfall](images/step4_scores.svg)

**Keyword spotting.** After the last block, the network averages its output over the whole second and gives one score for each of the 35 words. The word with the highest score is the answer.

```python
scores = out(x.sum(1) / mask.sum(1, keepdim=True))    # average over the second, then 35 scores
word = KEYWORDS[scores.argmax()]                      # the highest score wins
```

**Speech to text.** A final layer gives, for every 40-millisecond step, a score for each of 28 characters (the letters a to z, space and apostrophe) and for *blank*, meaning "no new character here". To read out a transcription, the model takes the most likely symbol at each step, merges repeats and removes the blanks:

```
steps:   h h _ e _ l l _ l o o _      (_ = blank)
result:  hello
```

The blank between the two *l*s keeps them apart, so *hello* does not collapse to *helo*.

From `ctc_greedy_decode`, in simplified form:

```python
out, prev = [], 0
for s in log_probs.argmax(-1):      # the most likely symbol at each 40 ms step
    if s != prev and s != 0:        # skip repeats and blanks (0)
        out.append(ALPHABET[s - 1])
    prev = s
```

**Speech to text with the language model.** Taking the most likely letter at each step often spells by ear. The language model helps choose a better text:

- 📖 **What it is:** a second Mamba-2-style network (3.34M parameters) that reads text one character at a time and predicts the next one. It has learned spelling and common word patterns from English books. It never hears the recording.
- 🔍 **Beam search:** instead of one letter per step, the decoder keeps the 16 most likely transcriptions so far. At each step it extends them with the letters the speech model heard, and ranks them by two scores added together: how well the text matches the sound, and how likely the language model finds the text. A weight sets how much the language model counts, and a small bonus per letter stops it from preferring short transcriptions. Both were chosen on 200 dev-clean recordings.
- ⚡ **Why an SSM suits this:** extending a transcription by one letter only updates the language model's fixed-size state, one quick step, instead of rereading the whole text. The notebook decodes 64 recordings together, so each language-model step on the GPU serves all of them.

```
speech model alone:   after early night fall the yellow lamps would light hp here and there …
with language model:  after early nightfall the yellow lamps would light up here and there …
```

✅ Checked in testing: the language model's step-by-step mode gives the same predictions as reading a whole sentence at once (largest difference 2 × 10⁻⁶), and decoding many recordings together gives exactly the same text as decoding them one by one.

```python
text = ctc_beam_search(log_probs, lm=lm, beam=16)
# each candidate's score = sound score + weight × language-model score + small bonus × number of letters
```

## 📚 Step 5: The network learns from examples

Training repeats one cycle: the network answers a batch of recordings, its answers are compared with the correct ones, and all its numbers are adjusted slightly so that the correct answers become more likely. One pass over all the training recordings is an epoch. The learning rate, the size of each adjustment, rises at first and then falls over the run. After every epoch the model is checked on validation recordings, which are never used for training, and the epoch that does best there is kept.

![Step 5: a batch of recordings with their right answers goes through the network, the loss compares its answers with the right ones, and every number is adjusted by a small step, batch after batch. After each epoch, the model is checked on validation clips, and the best epoch is kept](images/step5_learning.svg)

All three notebooks end each training step the same way, shown here without mixed precision:

```python
optimizer.zero_grad()
loss.backward()                                            # a gradient for every number in the network
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # keep any single step from being too large
optimizer.step()                                           # adjust every number slightly
```

### Keyword spotting

**Data.** Speech Commands v0.02 (Warden, 2018): 105,829 one-second recordings of 35 words by 2,618 speakers. The dataset's official lists put each speaker in only one of the training (84,843 recordings), validation (9,981) and test (11,005) sets.

**Training.** 25 epochs for each model, in batches of 256 recordings, keeping the epoch with the best validation accuracy. To make the models robust, each training recording is changed at random every time it is used:

- shifted by up to 0.1 seconds earlier or later
- mixed, 80% of the time, with background noise from the dataset's own recordings: running water, washing dishes, an exercise bike, a cat meowing, and white and pink noise
- partly blanked out with SpecAugment (Park et al., 2019): two random stretches of time and two random bands of pitch are set to zero

```python
mel, mask = model.features(augment(waves))                       # shifted, and mixed with background noise
logits = model.forward_features(spec_augment(mel, mask), mask)   # stretches of time and pitch blanked out
loss = F.cross_entropy(logits, labels, label_smoothing=0.1)      # compare with the right word
```

### Speech to text

![Speech-to-text training: 100.7 hours of train-clean-100 recordings, changed in speed and with SpecAugment, go through the model, CTC compares its scores with the transcript, which has no timing, and the weights are adjusted, for 15 epochs. The epoch with the lowest error on 500 dev-clean clips is kept](images/stt_training.svg)

**Data.** LibriSpeech (Panayotov et al., 2015), English read from public-domain audiobooks:

| Part | Used for | Recordings | Hours | Speakers |
|---|---|---|---|---|
| train-clean-100 | Training | 28,539 | 100.7 | 251 |
| dev-clean | Choosing the best epoch (a fixed set of 500 recordings) | 2,703 | 5.4 | 40 |
| test-clean | The final result | 2,620 | 5.4 | 40 |

No speaker appears in more than one part, and the notebook checks this before training.

**CTC training.** The transcripts say which letters a recording contains, but not when each one is spoken. CTC (connectionist temporal classification, Graves et al., 2006) solves this: it adds up the probability of every way the letters could be spread over the steps, with blanks in between, and training raises that total. No timing labels are needed.

```python
log_probs, lengths = model.forward_features(spec_augment(mel, mask), mask)
loss = F.ctc_loss(log_probs.transpose(0, 1), targets, lengths, target_lengths)   # adds up every possible timing, so none has to be given
```

**Training.** 15 epochs, keeping the epoch with the lowest character error rate on the 500 validation recordings. Recordings of similar length are batched together, about 240 seconds of audio per batch, so little of each batch is padding. Each batch is sped up or slowed down by up to 10%, and SpecAugment blanks out up to two stretches of time and two bands of pitch.

**Memory.** 100 hours of audio would need about 11.6 GB of memory as raw sound, more than a free Colab runtime has. The notebook keeps only the spectrograms, stored compactly as 16-bit numbers: 6.4 GB, moved to the GPU one batch at a time.

### The language model

**Data.** The [LibriSpeech language-model text](https://www.openslr.org/11) (public domain): 40,418,261 sentences from public-domain books, prepared by the LibriSpeech authors without the books used for testing. The file is sorted alphabetically, so the notebook keeps every 14th sentence, an evenly spread sample of 2,887,010 sentences (305M characters). 8 sentences that also appear in the dev-clean or test-clean transcripts are removed, so the results are not helped by text the model has already seen.

**Training.** Instead of a set number of epochs, training runs for a fixed 45 minutes on the T4 GPU: 3,687 steps, each reading 64 windows of 512 characters, 121M characters in all. Its error is measured in bits per character, roughly how many yes-or-no guesses it needs on average to name the next character. Guessing blindly among the 29 symbols would take about 4.9. The model went from 1.91 after 3 minutes to 1.63 at the end. Asked to continue *she opened the*, it wrote *she opened the sky with a steady shrill breath of perfection*: English words and rhythm, which is what spelling correction needs.

```python
logits = lm(x[:, :-1])                                                         # read windows of 512 characters
loss = F.cross_entropy(logits.reshape(-1, LM_VOCAB), x[:, 1:].reshape(-1))     # predict each next character
```

### The loss curves

![Keyword spotting: training loss falls from 3.074 to 0.932 for S4D and from 2.916 to 0.875 for the Mamba-2-style model over 25 epochs. Speech to text: CTC loss falls from 1.798 to 0.282 over 15 epochs. Language model: validation bits per character fall from 1.912 after 3 minutes to 1.626 after 45 minutes.](images/loss_curves.svg)

The loss is the error the network makes, measured during training. Lower means its scores favor the right answers more strongly. Each chart has its own scale.

- 🔑 **Keyword spotting:** both models drop fast in the first five epochs, then improve slowly. The Mamba-2-style model is slightly lower at every epoch (0.875 against 0.932 at the end). The loss levels off near 0.9 rather than 0 partly because of label smoothing: the training targets put about 90% on the right word and spread the rest over all 35, which keeps the model from becoming overconfident.
- 📝 **Speech to text:** the CTC loss falls from 1.798 to 0.282 and is still falling slowly at epoch 15.
- 💬 **Language model:** this curve uses validation text it never trains on, in bits per character (see above). It falls from 1.912 to 1.626 and flattens toward the end of the 45 minutes.

### Saving progress

All three notebooks save their progress regularly, to Google Drive when it is connected: the two speech notebooks after every epoch, the language-model notebook every 3 minutes. Each save holds everything needed to continue: the model, the optimizer, the learning-rate schedule and, for keyword spotting, the state of the random number generators. After a disconnect, *Run all* loads the data again and continues where training stopped. For the speech notebooks, a resumed run gives the same results as an uninterrupted one. This was checked by stopping a short run partway and comparing it with an uninterrupted run.

## 📏 How the results are measured

- **Accuracy** (keyword spotting): the share of test recordings recognized correctly.
- **Character error rate (CER)** (speech to text): the smallest number of letters that must be added, removed or changed to turn the transcription into the correct text, divided by the number of letters in the correct text. Spaces count as characters.
- **Word error rate (WER)**: the same, counted in whole words.

For example, if the correct text is *the cat sat* and the model writes *the cad sat*, one letter of eleven is wrong (CER 9%), but one word of three is wrong (WER 33%). That is why the word error rate of a model that spells letter by letter is much higher than its character error rate.

Both test sets contain clear, carefully spoken recordings by speakers not heard in training. Clear speech in a quiet room gives results closest to these. The README gives an everyday example.

### Keyword spotting and speech to text side by side

| | 🎙️ Keyword spotting | 📝 Speech to text |
|---|---|---|
| 🎯 Task | Recognizes which of 35 words was said | Writes out any English speech as text |
| ⏱️ Input | One second per word. The app cuts longer recordings at the pauses | Up to 30 seconds at once |
| 🔊 Sound picture | 40 frequency bands, one step every 10 ms | 80 frequency bands, one step every 40 ms |
| 🏁 Output | One score per word for the whole second | Every 40 ms, a score for each of 28 characters (a to z, space, apostrophe) and a blank |
| 🧠 Models | S4D (1.21M parameters) and Mamba-2-style (1.33M), compared | Mamba-2-style (6.92M), plus an optional SSM language model (3.34M) |
| 📚 Training data | Speech Commands v0.02 | LibriSpeech, 100.7 hours from 251 speakers |
| 📏 Test result | 95.5% (S4D) and 96.3% (Mamba-2-style) accuracy on 11,005 recordings | 5.4% CER and 13.5% WER with the language model, on 2,620 recordings |

## 🖥️ The app

The app runs inference: it uses the trained models on new recordings, and no training happens in it. `app.py` loads the trained models from `weights/` and runs them locally. It is reachable only from the computer it runs on (address 127.0.0.1), and recordings are not sent anywhere.

- 🎙️ **Keyword spotting.** The models were trained on one-second recordings with one word each. The app finds the words in a longer recording by its pauses: it measures the loudness every 10 milliseconds, treats anything clearly above the background as speech, and joins gaps shorter than 0.2 seconds, because a word such as *seven* dips briefly in the middle. It then cuts one second around each word and asks both models about each. If it finds no clear pauses, it uses the loudest second.

  ![The app's keyword-spotting tab: an uploaded recording of three, five and seven, and both models' answers with their scores](images/app_keyword_spotting.png)

  📷 The app on a laptop, with a 4.5-second recording of *three*, *five* and *seven* made from Speech Commands test clips by one speaker not heard in training. Both models find all three words, with scores from 86% to 92%.
- 📝 **Speech to text.** The model transcribes up to 30 seconds of audio at once. A switch turns the language model on or off. With it, a 10-second recording takes under 4 seconds on a laptop. Version 2 has its own app, `v2/app.py`, described [below](#️-the-version-2-app).
- 🎲 **No seed.** Nothing in the app is random: the models, the word finder and the beam search give the same result for the same recording every time.

![The app's speech-to-text tab with an uploaded recording and its transcription](images/app_speech_to_text.png)

📷 The app on a laptop, transcribing a 6.6-second LibriSpeech test-clean recording (672-122797-0057) by a speaker not heard in training. The transcription matches the correct text word for word.

## 🚀 Version 2

Version 1 already heard most sounds correctly, and most of its remaining errors were about words: words ran together or split in the wrong place, some were misheard, and its language model removed about half of the word errors but not all. Version 2 keeps the same design and changes what the model writes, how much it hears in training and how its output becomes text. [VERSIONS.md](VERSIONS.md) has the full comparison.

| Problem in version 1 | Cause | Change in version 2 |
|---|---|---|
| ⏸️ Words run together or split in the wrong place | A space was one more letter, and nothing knew which strings were words | Pieces of words that mark where a word starts, and a word list that allows only real words |
| 👂 Misheard words | 100 hours from 251 speakers, and a 6.92M-parameter model | 961 hours from 2,338 speakers, and a 26.6M-parameter model |
| 💬 A compact language model | 3.34M parameters, letters, 45 minutes on a sample of the text | 10.0M parameters, pieces of words, 3.5 hours on all of the text |
| 🎤 Everyday microphones | Clean read speech only | Rough audio during training |

### 🔤 Pieces of words

![Pieces of words: starting from single letters of the training transcripts, the most common pair is joined again and again until there are 1,000 pieces, where ▁ marks the start of a word. Example: chapter one missus rachel lynde is surprised becomes ▁ch ap ter ▁one ▁missus ▁r ac he l ▁l y nd e ▁is ▁sur p r ised](images/v2_pieces.svg)

Instead of 28 characters, the version 2 model writes 1,000 pieces of words. The pieces are learned from the training transcripts by byte-pair encoding: start from single letters and keep joining the pair that appears most often, until there are 1,000 pieces. Common words become one piece, and rare words are spelled from a few. ▁ marks a piece that starts a word, so where each word begins is part of what the model predicts. An example from the training log:

```
chapter one missus rachel lynde is surprised
▁ch ap ter ▁one ▁missus ▁r ac he l ▁l y nd e ▁is ▁sur p r ised
```

The pieces are learned with the `tokenizers` library, in `v2/ssm_speech_v2.py`, shortened:

```python
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁")        # ▁ marks the start of a word
trainer = trainers.BpeTrainer(vocab_size=1000, initial_alphabet=letters)   # start from single letters
tokenizer.train_from_iterator(training_transcripts, trainer)               # join the most common pairs
```

### 📋 Only real words: the word list

The 200,000 most common words of the LibriSpeech language-model text are stored as a tree of pieces: each path from the root spells one listed word. During beam search, a candidate text may only add a piece that continues a listed word, and a new word may only start where a listed word is complete. A word break can therefore fall only between two real words, and made-up spellings such as *fervvent* disappear. The check in `v2/ssm_speech_v2.py`:

```python
def step(self, node, piece):
    if self.starts_word[piece]:                          # the piece starts a new word:
        if node != 0 and not self.is_word[node]:         #   only after a complete listed word
            return None
        node = 0
    elif node == 0:                                      # a word cannot start in the middle
        return None
    return self.children[node].get(piece)                # None when no listed word goes this way
```

The language model then ranks the candidates that pass, as in version 1, but on pieces of words. A sentence takes far fewer pieces than letters, so it needs far fewer language-model steps.

### 🌧️ Rougher practice audio

Every training batch is changed on the GPU in ways everyday microphones and rooms change sound, each on a random half of the recordings and with a random strength:

- 🔇 **Muffled or thin sound:** fewer high tones, as through a cheap microphone, or less bass, as from a small speaker.
- 📻 **Generated noise:** hiss, rumble or anything in between, 5 to 30 dB quieter than the speech.
- 🔌 **Mains hum** at 50 or 60 Hz, also 5 to 30 dB quieter than the speech.
- 📢 **Volume changes** of up to 12 dB louder or quieter, which sometimes clip the loudest parts.

All the noise is generated by the code. No noise recordings are used.

### 📚 Bigger model, more recordings

| Part | Used for | Recordings | Hours | Speakers |
|---|---|---|---|---|
| train-clean-100 | Training | 28,539 | 100.6 | 251 |
| train-clean-360 | Training | 104,014 | 363.6 | 921 |
| train-other-500 | Training (less clear recordings) | 148,688 | 496.9 | 1,166 |
| dev-clean | Choosing the best checkpoint (500 recordings) and the language-model weight (200 recordings) | 2,703 | 5.4 | 40 |
| test-clean | The final result | 2,620 | 5.4 | 40 |
| test-other | The final result on harder recordings | 2,939 | 5.3 | 33 |

Version 2 adds up the length of each recording. Version 1 counted its 10 ms spectrogram frames instead, which gives 100.7 hours for train-clean-100.

The speech model keeps version 1's design (two convolutions, then Mamba-2-style blocks read forward and backward) and grows from 8 blocks of 256 channels to 14 blocks of 384 channels: 26.6M parameters. The language model has 10 blocks of 384 channels: 10.0M parameters.

### 🚂 Training on two GPUs

- 📝 **Speech to text:** 4 passes over the 961 hours, 17,923 steps each, with 200 seconds of audio per step split across the two GPUs. Mixed precision (16-bit numbers where they are safe) roughly halves the memory per step. Training took 9.1 hours and saved its progress every 20 minutes. A guard was ready to skip any batch that ran out of GPU memory, and none had to be skipped.
- 💬 **Language model:** all 40,418,011 sentences of the LibriSpeech text, after 250 that also appear in dev or test transcripts were removed. 3.5 hours of training read 0.60 billion pieces.

<p align="center"><img src="images/loss_curves_v2.svg" width="760" alt="Version 2 training curves. Speech to text: the validation word error rate falls from 54.7% after 0.33 hours to 9.6% after 9.07 hours, with a best of 9.4%. Language model: the held-out loss falls from 3.106 after 0.33 hours to 2.818 after 3.5 hours, with a best of 2.812."></p>

- 📝 **Speech to text:** the validation word error rate falls fast in the first two hours and then keeps improving slowly. It levels off near 9.5% in the last pass, as the step size reaches its smallest values. The best checkpoint, at 9.4%, is kept.
- 💬 **Language model:** the held-out loss falls from 3.106 to 2.812 at best and is still falling slowly at the end.

### 📊 Version 2 results

All three ways of decoding read the same speech-model output for every recording:

| Decoding | test-clean: character / word error rate | test-other: character / word error rate |
|---|---|---|
| 🥇 Plain: the most likely piece at each step | 3.7% / 9.7% | 10.7% / 22.7% |
| 📋 Beam search with the word list | 3.3% / 8.4% | 10.2% / 21.2% |
| 💬 Beam search with the word list and the language model | 2.9% / 5.6% | 9.4% / 14.8% |

The language model's weight (0.9) and the bonus per piece (1.0) were chosen on 200 dev-clean recordings, then measured once on the test sets.

```
correct text:   you will allow me to suggest said he that that is a matter of opinion
plain:          you allow me to suggest said he but that is a matter of opinion
with both:      you will allow me to suggest said he but that is a matter of opinion
```

- ✍️ **Spelling:** the word list turns *fervvent* into *fervent*, and the language model puts back short words such as *will*.
- 🧩 **What stays hard:** rare names and rare words (*hester prynne* became *hester prime*, and *frontispiece* became *front piece*), strong accents and very casual speech, which are rare in books read aloud.
- ⏱️ **On a laptop CPU (6 threads),** 10 seconds of speech take about 0.23 seconds with plain decoding, 0.24 seconds with the word list and 1.6 seconds with the word list and the language model.

### 🖥️ The version 2 app

`streamlit run v2/app.py` opens the same app with the version 2 speech model. A *Decoding* choice switches between the three ways above, and the page shows how long the transcription took and the test results of the chosen decoding as character and word accuracy (100% minus the error rate). Keyword spotting is unchanged and uses the version 1 models.

<p align="center"><img src="images/app_v2_speech_to_text.png" width="860" alt="The version 2 app's speech-to-text tab in dark mode: the decoding choice set to word list and language model, an uploaded 6-second recording, and the transcription yes in reality those were happy times, done in 1.1 seconds, with the test results shown as character and word accuracy."></p>

📷 The version 2 app on a laptop CPU, transcribing the same 6.6-second LibriSpeech test-clean recording (672-122797-0057) as the version 1 screenshot above, in 1.1 seconds. The transcription matches the correct text word for word.

**On a laptop microphone.** The same app with a sentence recorded live on a laptop's built-in microphone by a speaker the model has never heard:

<p align="center"><img src="images/app_v2_laptop_microphone.png" width="860" alt="The version 2 app in dark mode with a 9-second recording from the laptop microphone, transcribed as the sky is blue and the grass is green, in 3.2 seconds, with the word list and the language model."></p>

📷 A 9.3-second recording of *the sky is blue and the grass is green*, transcribed word for word in 3.2 seconds on the laptop CPU, with the word list and the language model.

How it got there:

- 📝 **The speech model** turns the recording into scores for its 1,000 pieces of words, every 40 milliseconds. Short pauses between the words make it clear where each word starts.
- 📋 **The word list** keeps only candidate texts made of real words, so a half-heard *bl* can only become a listed word such as *blue*.
- 💬 **The language model** ranks the candidates that remain and picks the one that reads as likely English: *the sky is blue* rather than *the skies blue*.

## 🎯 Scope

These models are a from-scratch study of state space models for speech, trained on free GPUs: version 1 in under five hours on one, and version 2 in about 13 hours on two. The README's [Scope](README.md#-scope) section explains the choices behind that scope.

## 🗂️ Glossary

| Term | Meaning |
|---|---|
| **Spectrogram** | A picture of a sound: how much energy it has at each pitch, snapshot by snapshot |
| **SSM (state space model)** | A layer that reads a sequence step by step and keeps a running summary, the state |
| **S4D** | An SSM whose update is the same at every step, so it can run as one fixed filter |
| **Mamba-2** | An SSM that decides from the input at every step how much to keep and how much to take in |
| **CTC** | A way to train speech to text without knowing when each letter or piece is spoken |
| **Blank** | The CTC symbol for "nothing new at this step" |
| **Piece of a word** | One of the 1,000 units version 2 writes. ▁ marks a piece that starts a word |
| **Beam search** | Decoding that keeps the 16 most likely texts so far, instead of only one |
| **Language model** | A network trained on text alone that scores how likely a sentence is |
| **Word list** | The 200,000 words version 2 is allowed to write |
| **CER / WER** | Character and word error rate: the share of characters or words that must be changed to reach the correct text |
| **Epoch** | One pass over all the training recordings |
| **Validation** | Recordings set aside to choose the best checkpoint, never used for training |
| **Mixed precision** | Using 16-bit numbers where they are safe, which saves GPU memory and time |

## 📜 References

The datasets, libraries and papers this repo builds on are listed in [REFERENCES.md](REFERENCES.md).
