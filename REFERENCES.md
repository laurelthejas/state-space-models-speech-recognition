# References

The code and documentation in this repository are covered by the MIT license in [LICENSE](LICENSE). The datasets and libraries below are downloaded at run time, are not stored in this repository, and keep their own licenses. The papers at the end describe the published methods and datasets this repo builds on.

## Datasets

- **[Speech Commands v0.02](https://arxiv.org/abs/1804.03209)**, by Pete Warden. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Trains and tests the keyword spotter.
- **[LibriSpeech](https://www.openslr.org/12)**, by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Trains and tests speech to text: train-clean-100 for version 1, and all three training parts (961 hours) for version 2. Version 1 downloads it from a [Hugging Face copy](https://huggingface.co/datasets/k2-fsa/LibriSpeech), with [OpenSLR](https://www.openslr.org/12) as the fallback. Version 2 reads a copy attached to the Kaggle notebook, used only after its files matched the official OpenSLR checksums.
- **[LibriSpeech language-model text](https://www.openslr.org/11)**, prepared by Vassil Panayotov with Daniel Povey and Sanjeev Khudanpur from public-domain books. Public domain. Trains the character-level language model of version 1, and the sub-word language model and the 200,000-word list of version 2.

The trained models on Hugging Face were trained on these datasets and name them in the same way. Two of the speech-to-text screenshots in DETAILS.md show the transcription of the same LibriSpeech test recording, and the third shows a recording from a laptop microphone.

## Libraries

PyTorch, NumPy, SciPy, matplotlib, soundfile, Streamlit, safetensors and tokenizers keep their own licenses.

## Papers

- Albert Gu, Ankit Gupta, Karan Goel and Christopher Ré. *On the Parameterization and Initialization of Diagonal State Space Models.* NeurIPS 2022. The S4D model.
- Tri Dao and Albert Gu. *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality.* ICML 2024. Mamba-2 and its SSD algorithm.
- Pete Warden. *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition.* arXiv:1804.03209, 2018.
- Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur. *Librispeech: An ASR Corpus Based on Public Domain Audio Books.* ICASSP 2015.
- Alex Graves, Santiago Fernández, Faustino Gomez and Jürgen Schmidhuber. *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks.* ICML 2006. The CTC training used for speech to text.
- Rico Sennrich, Barry Haddow and Alexandra Birch. *Neural Machine Translation of Rare Words with Subword Units.* ACL 2016. Byte-pair encoding, which version 2 uses to learn its 1,000 pieces of words.
- Awni Y. Hannun, Andrew L. Maas, Daniel Jurafsky and Andrew Y. Ng. *First-Pass Large Vocabulary Continuous Speech Recognition using Bi-Directional Recurrent DNNs.* arXiv:1408.2873, 2014. CTC prefix beam search with a character-level language model.
- Caglar Gulcehre, Orhan Firat, Kelvin Xu, Kyunghyun Cho, Loic Barrault, Huei-Chi Lin, Fethi Bougares, Holger Schwenk and Yoshua Bengio. *On Using Monolingual Corpora in Neural Machine Translation.* arXiv:1503.03535, 2015. Shallow fusion: adding a language model's score while decoding.
- Daniel S. Park, William Chan, Yu Zhang, Chung-Cheng Chiu, Barret Zoph, Ekin D. Cubuk and Quoc V. Le. *SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition.* Interspeech 2019.
