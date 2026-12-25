# Data notice

## Sources

| Language | Source | Terms |
|---|---|---|
| Japanese | AnkiWeb shared deck "Japanese Core Vocab (big one)", https://ankiweb.net/shared/info/2112246396 | No author named, no licence stated |
| Japanese | AnkiWeb shared deck "Core 2k/6k Optimized Japanese Vocabulary with Sound, Part 01", a repackaging of "Core 2k/6k Optimized Japanese Vocabulary", https://ankiweb.net/shared/info/1237389412 | No author named, no licence stated |
| Chinese, Korean, Japanese top-up | OPUS-100 (English-Chinese, English-Korean and English-Japanese) | Mixed-licence compilation, see the OPUS-100 documentation |

## What is and is not published

The raw decks and the filtered sentence files are not redistributed, because the permission to publish them is unknown and the compilers of the decks could not be identified. The repository publishes the cleaning and sampling scripts, the counts at every filtering step, and all aggregate statistics.

The decks are publicly offered for download on AnkiWeb, and this study uses them only as input text for timing and fidelity measurements. The basis for their use is that of publicly shared study material and not that of a stated licence.

## Rebuilding the corpora

1. Download the two Japanese decks from AnkiWeb and export them as text, then place the pooled file at `data/raw/ja_anki_pool.csv`.
2. Build the Japanese corpus with `python -m src.data.build_ja_corpus`.
3. Build the Chinese and Korean corpora with `python -m src.data.build_opus_corpus --lang zh` and `--lang ko`.
4. Check the result with `python -m src.data.corpus_audit`.

Model checkpoints are downloaded from Hugging Face under their own licences: `izumi-lab/electra-small-japanese-discriminator`, `hfl/chinese-electra-180g-small-discriminator` and `monologg/koelectra-small-v3-discriminator`.

## Requests

If you are a rights holder of any of these sources and want a change, please open an issue in this repository.
