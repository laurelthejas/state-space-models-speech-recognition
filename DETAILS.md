# 🎙️ How the State Space Speech Models Work

This page explains the models in `keyword_spotting.ipynb` and `speech_to_text.ipynb`, how they are trained and how the results are measured. For setup steps, see the [README](README.md).

## 🧭 The big picture

```
recording → spectrogram → neural network of SSM layers → scores → word or text
```

1. 🎛️ **Sound becomes a picture.** The recording is turned into a spectrogram: 100 snapshots per second, each showing how much energy the sound has at each pitch. Different speech sounds leave different patterns, much like fingerprints.
2. 🔁 **SSM layers read the picture in order.** The neural network is a stack of layers, each holding numbers learned in training. Its core layers are state space models: they move through the snapshots one by one and keep a running summary, the state, of what they have heard so far. Reading forward and backward lets every moment use what comes before and after it.
3. 🎚️ **Mamba chooses what to remember.** S4D updates its summary the same way at every step. The Mamba-2-style SSM decides at each step, from the sound itself, how much to keep and how much to take in, so it can hold on through a pause and react at the start of a new sound.
4. 🏁 **Scores become an answer.** For keyword spotting, the network gives one score per word for the whole second, and the highest score wins. For speech to text, it gives a score for every letter at every 40 ms step, and the most likely letters, joined together, become the text.
5. 📚 **The network learns from examples.** Nobody writes rules for which sound is which letter. Training shows the network tens of thousands of recordings with their correct answers, and after each batch adjusts its numbers slightly so the correct answer becomes more likely. Over many passes through the data, it learns which sound patterns belong to which words and letters.

The sections below follow the same five steps, then cover how the results are measured, the app and the scope.

## 🎛️ Step 1: Sound becomes a picture

Both tasks start from a log-mel spectrogram, a picture of how much energy the sound has at each pitch over time:

- The audio is converted to 16,000 samples per second, in mono.
- Every 10 milliseconds, the last 25 milliseconds of sound are split into frequencies (40 bands for keyword spotting, 80 for speech to text).
- The bands are spaced on the mel scale, which follows how people hear pitch: finer at low pitches, coarser at high ones.
- The energies are put on a logarithmic scale, like decibels, and each band is normalized per recording, so loudness and microphone matter less.

The features are computed for each recording on its own. ✅ Checked in testing: neither SSM block changes its output for a clip when it is batched with longer clips (difference below 10⁻⁶).

## 🔁 Step 2: SSM layers read the picture in order

### What a state space model does

An SSM layer reads the audio one step at a time, one step per 10 ms (keyword spotting) or 40 ms (speech to text), and carries a hidden state *h* from step to step. At each step, the state partly decays, takes in the new input *x*, and produces the output *y*:

```
h(t) = a(t) · h(t−1) + b(t) · x(t)        a(t) between 0 and 1: how much of the state is kept
y(t) = c(t) · h(t)
```

States whose *a* is close to 1 remember across the whole recording; smaller values follow only the last few steps. The two SSMs differ in where *a*, *b* and *c* come from: fixed after training in S4D (below), computed from the input at every step in Mamba-2 (Step 3).

### How the layers are stacked

Each SSM layer sits inside a block, and the blocks are stacked, so deeper layers combine short sound patterns into whole words. Every SSM reads the recording forward and backward, so every step can use both what came before and what comes after.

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

The state is split into 8 heads that work side by side. At every step, each head decides from the current input how quickly to forget and how strongly to take in the new sound. A gate, also computed from the input, then controls how much of each head's output passes on.

Because *a* changes at every step, the layer cannot be one fixed filter like S4D. A plain step-by-step loop would be slow on a GPU, so the model uses Mamba-2's SSD algorithm:

- The clip is cut into chunks of 32 steps.
- Inside each chunk, all outputs are computed together as matrix products, which GPUs do quickly.
- Between chunks, only the state at the end of each chunk is passed on.

✅ Checked in testing: this gives the same output as the step-by-step loop (largest difference 4 × 10⁻⁶), also for clips whose length is not a multiple of 32.

The code is written from the paper in plain PyTorch, without the official `mamba-ssm` package, whose custom GPU code is faster but hard to install on Colab.

## 🏁 Step 4: Scores become an answer

**Keyword spotting.** After the last block, the network averages its output over the whole second and gives one score for each of the 35 words. The word with the highest score is the answer.

**Speech to text.** A final layer gives, for every 40-millisecond step, a score for each of 28 characters (the letters a to z, space and apostrophe) and for *blank*, meaning "no new character here". To read out a transcription, the model takes the most likely symbol at each step, merges repeats and removes the blanks:

```
steps:   h h _ e _ l l _ l o o _      (_ = blank)
result:  hello
```

The blank between the two *l*s keeps them apart, so *hello* does not collapse to *helo*.

## 📚 Step 5: The network learns from examples

Training repeats one cycle: the network answers a batch of recordings, its answers are compared with the correct ones, and all its numbers are adjusted slightly so that the correct answers become more likely. One pass over all the training recordings is an epoch. The learning rate, the size of each adjustment, rises at first and then falls over the run. After every epoch the model is checked on validation recordings, which are never used for training, and the epoch that does best there is kept.

### Keyword spotting

**Data.** Speech Commands v0.02 (Warden, 2018): 105,829 one-second recordings of 35 words by 2,618 speakers. The dataset's official lists put each speaker in only one of the training (84,843 recordings), validation (9,981) and test (11,005) sets.

**Training.** 25 epochs for each model, in batches of 256 recordings, keeping the epoch with the best validation accuracy. To make the models robust, each training recording is changed at random every time it is used:

- shifted by up to 0.1 seconds earlier or later;
- mixed, 80% of the time, with background noise from the dataset's own recordings: running water, washing dishes, an exercise bike, a cat meowing, and white and pink noise;
- partly blanked out with SpecAugment (Park et al., 2019): two random stretches of time and two random bands of pitch are set to zero.

### Speech to text

**Data.** LibriSpeech (Panayotov et al., 2015), English read from public-domain audiobooks:

| Part | Used for | Recordings | Hours | Speakers |
|---|---|---|---|---|
| train-clean-100 | Training | 28,539 | 100.7 | 251 |
| dev-clean | Choosing the best epoch (a fixed set of 500 recordings) | 2,703 | 5.4 | 40 |
| test-clean | The final result | 2,620 | 5.4 | 40 |

No speaker appears in more than one part; the notebook checks this before training.

**CTC training.** The transcripts say which letters a recording contains, but not when each one is spoken. CTC (connectionist temporal classification, Graves et al., 2006) solves this: it adds up the probability of every way the letters could be spread over the steps, with blanks in between, and training raises that total. No timing labels are needed.

**Training.** 15 epochs, keeping the epoch with the lowest character error rate on the 500 validation recordings. Recordings of similar length are batched together, about 240 seconds of audio per batch, so little of each batch is padding. Each batch is sped up or slowed down by up to 10%, and SpecAugment blanks out up to two stretches of time and two bands of pitch.

**Memory.** 100 hours of audio would need about 11.6 GB of memory as raw sound, more than a free Colab runtime has. The notebook keeps only the spectrograms, stored compactly as 16-bit numbers: 6.4 GB, moved to the GPU one batch at a time.

### Saving progress

Both notebooks save everything needed to continue after every epoch: the model, the optimizer, the learning-rate schedule and, for keyword spotting, the state of the random number generators. The file goes to Google Drive when it is connected. After a disconnect, *Run all* loads the data again and continues after the last finished epoch. A resumed run gives the same results as an uninterrupted one; this was checked by stopping a short run partway and comparing it with an uninterrupted run.

## 📏 How the results are measured

- **Accuracy** (keyword spotting): the share of test recordings recognized correctly.
- **Character error rate (CER)** (speech to text): the smallest number of letters that must be added, removed or changed to turn the transcription into the correct text, divided by the number of letters in the correct text. Spaces count as characters.
- **Word error rate (WER)**: the same, counted in whole words.

For example, if the correct text is *the cat sat* and the model writes *the cad sat*, one letter of eleven is wrong (CER 9%), but one word of three is wrong (WER 33%). That is why the word error rate of a model that spells letter by letter is much higher than its character error rate.

Both test sets contain clean, carefully spoken recordings, so these results are best-case figures. Recordings made with a laptop microphone, casual speech and accents unlike those in the training data produce more errors; the README gives an example.

## 🖥️ The app

The app (`app.py`) loads the trained models from `weights/` and runs them on your computer. It is reachable only from your own computer (address 127.0.0.1); recordings are not sent anywhere.

- 🎙️ **Keyword spotting.** The models were trained on one-second recordings with one word each. The app finds the words in a longer recording by its pauses: it measures the loudness every 10 milliseconds, treats anything clearly above the background as speech, and joins gaps shorter than 0.2 seconds, because a word such as *seven* dips briefly in the middle. It then cuts one second around each word and asks both models about each. If it finds no clear pauses, it uses the loudest second.
- 📝 **Speech to text.** The model transcribes up to 30 seconds of audio at once.

![The app's speech-to-text tab with an uploaded recording and its transcription](assets/app_speech_to_text.png)

📷 The app on a laptop, transcribing a 6.6-second LibriSpeech test-clean recording (672-122797-0057) by a speaker not heard in training. The transcription matches the correct text word for word.

## 🎯 Scope

These models are a from-scratch study of state space models for speech, trained in under four hours on one free GPU, rather than a general-purpose speech recognizer trained at large scale. The README's [Scope and limitations](README.md#-scope-and-limitations) section explains the choices behind that scope and how it compares with large-scale systems such as Whisper.
