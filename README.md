# Daad-Aligner

A small Arabic forced aligner. Give it a recording and its transcript, and it tells you when each word starts and ends.

- **Small:** 9 million parameters, 36 MB. It runs on a GPU or a normal processor, about 7 times faster than real time on short clips.
- **Plain text in:** no diacritics, pronunciation dictionary or dialect setting needed.
- **Real speech:** it handles English words inside Arabic, and leaves "eeh" and "aah" out of the words when the transcript does.
- **Tells you when it isn't sure:** doubtful words are marked, so you know where to listen.
- **Output:** subtitles (`.srt`), Praat (`.TextGrid`), JSON or a table.

## Demo

<a href="https://huggingface.co/you25ssef/Daad-Aligner#demo"><img src="demo.png" width="360" alt="Play the demo video on Hugging Face"></a>

Our own recording, in Egyptian Arabic mixed with English. Each word lights up at the times the model gave, unedited.

## How it works

![Architecture: a network scores the sounds in the recording, the transcript gives the possible sounds, and the best path between them gives the word timings](architecture.png)

1. **Listen.** A small convolutional network looks at the recording every 10 ms and scores 39 possibilities: silence and 38 sounds.
2. **Read.** Each letter of the transcript becomes the sounds it may stand for. Short vowels are optional, so no diacritics are
   needed, and Egyptian sounds are included, such as ج as g and ق as a glottal stop.
3. **Match.** A search finds the best path through those sounds, which gives each word its start and end.
4. **Tidy up.** Word edges beside a pause move to where the sound really starts or stops.

## Model details

| | |
|---|---|
| Parameters | 9.0 million (9,001,767) |
| Size | 36 MB, `model.safetensors`, 32-bit floats |
| Type | convolutional network, 10 residual blocks of 384 channels |
| Input | 16 kHz mono sound as 80 log-mel bands, 25 ms windows, one frame every 10 ms |
| Output | 39 scores per frame: silence and 38 sounds |
| Needs | Python 3.9 or later, PyTorch 2.0 or later |

## Use it
```bash
git clone https://github.com/Youssef-Barakat/Daad-Aligner
cd Daad-Aligner
pip install -r requirements.txt
python -m arabic_aligner clip.wav transcript.txt -o clip.srt
```

Run it from inside that folder. To use it from anywhere, or without git, install it as a package instead:

```bash
pip install https://github.com/Youssef-Barakat/Daad-Aligner/archive/refs/heads/main.zip
```

The model (36 MB) downloads by itself from [Hugging Face](https://huggingface.co/you25ssef/Daad-Aligner) the first time.

Or open the notebook, [daad_aligner_inference.ipynb](daad_aligner_inference.ipynb), and use your own recording.

From Python:

```python
from arabic_aligner import load_aligner

aligner = load_aligner()
for w in aligner.align("clip.wav", "النص هنا"):
    print(w.word, w.start, w.end, w.score, w.check)
```

`check` is true when the model found two different places for a word. A low `score` means the sound did not fit the word well.
Listen to those words. Not every mistake is marked.

## Daad-MFA, our baseline

Before Daad-Aligner, we trained our own Arabic model with the [Montreal Forced Aligner](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner) (MFA), the classic tool for this task. We call it Daad-MFA and
use it as a baseline below. It learned from 18.8 hours of Arabic speech, is not a neural network, and needs a pronunciation
dictionary. It is not an official MFA model, and it is not included in this repository.

## Evaluation

Share of word edges (starts and ends) within a given distance of the reference. Higher is better, except for "over 200 ms" and "words stretched". The best result is in bold. Every aligner started from plain text, except where noted.

### Standard Arabic (MSA)

**Everyday voices:** 98 clips from [WildPhonemes](https://doi.org/10.5281/zenodo.24484757), 916 words, 1,832 edges. Volunteers reading aloud. About half the sentences are MSA and half are classical (Quran, hadith and poetry). People checked the timings, which started from BFA and Montreal Forced Aligner output.

| | within 25 ms | within 50 ms | within 100 ms | over 200 ms |
|---|---|---|---|---|
| **Daad-Aligner** | 52.9% | 76.2% | 91.4% | 2.1% |
| BFA | **59.2%** | **79.3%** | **93.2%** | **1.6%** |
| Daad-MFA | 46.6% | 73.8% | 90.2% | 2.6% |
| ctc-forced-aligner | 41.5% | 70.3% | 88.0% | 3.9% |

**One studio speaker:** 100 clips from the Arabic Speech Corpus test set, 1,256 words, 2,387 edges.

| | within 25 ms | within 50 ms | within 100 ms | over 200 ms |
|---|---|---|---|---|
| **Daad-Aligner** | **74.8%** | **87.6%** | **94.1%** | **2.3%** |
| BFA | 54.0% | 79.9% | 93.6% | 2.7% |
| Daad-MFA | 71.0% | 86.1% | 93.8% | 3.7% |
| ctc-forced-aligner | 45.7% | 67.5% | 83.3% | 11.3% |

### Egyptian Arabic

**Timed clips:** 22 podcast and interview clips, 188 words, 233 edges.

| | within 25 ms | within 50 ms | within 100 ms | over 200 ms |
|---|---|---|---|---|
| **Daad-Aligner** | **72.1%** | **86.7%** | **94.8%** | **0.4%** |
| BFA | 59.7% | 79.4% | 90.6% | 6.9% |
| Daad-MFA | 53.6% | 75.5% | 85.8% | 8.6% |
| ctc-forced-aligner | 52.8% | 73.0% | 82.4% | 7.3% |

**Pauses:** 143 clear pauses in 90 interview clips, 1,689 words, 286 edges. It measures how close the nearest word edges are to each pause.

| | within 25 ms | within 50 ms | within 100 ms | over 200 ms | words stretched across the pause |
|---|---|---|---|---|---|
| **Daad-Aligner** | 36.0% | 47.9% | 53.1% | 38.5% | 2.8% |
| BFA | **41.3%** | **58.4%** | **65.4%** | **26.6%** | **0.0%** |
| Daad-MFA | 25.5% | 47.6% | 54.9% | 32.5% | 1.4% |
| ctc-forced-aligner | 4.9% | 11.9% | 17.8% | 58.4% | 26.6% |

**Podcasts:** 47 clips, 719 words, 1,438 edges. The least reliable test: its reference is lightly corrected aligner output.

| | within 25 ms | within 50 ms | within 100 ms | over 200 ms |
|---|---|---|---|---|
| **Daad-Aligner** | 61.4% | 83.4% | **92.6%** | **2.8%** |
| BFA | 42.9% | 62.9% | 77.4% | 12.2% |
| Daad-MFA | 52.8% | 75.2% | 86.2% | 7.5% |
| ctc-forced-aligner | **79.3%** | **86.8%** | 91.0% | 3.6% |

### Notes

- **Model sizes:** Daad-Aligner 36 MB (9.0M parameters), [BFA](https://github.com/speech-industry/bournemouth-forced-aligner) 59 MB (14.8M), Daad-MFA 61 MB (not a neural network), [ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner) 1.26 GB (315M).
- **BFA** used automatic diacritics.
- **Daad-MFA** on the studio speaker used the test's own vowelled transcripts, which helps it.
- No test recording was used in training.

## Limits

- The transcript must match what is said. Small differences are often handled, but words next to them can be wrong.
- A long "aah" can still be mistaken for part of a word, most often next to English words.
- Good for subtitles and for cutting recordings. Not precise enough for phonetics.
- Other dialects, noisy audio and overlapping speakers have not been tested.
- English words are matched by spelling rules, and no precise test of them exists. Digits are read as standard Arabic numbers.
- Up to 10 minutes of audio at a time.

## Licence

The code and the model are open source under Apache 2.0.
