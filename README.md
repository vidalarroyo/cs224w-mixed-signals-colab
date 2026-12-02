# Mixed Signals: do DJs know what listeners like?

Colab companion to the Stanford **CS224W** final project of Aliya Alsafa, Aryan Khanna and Vidal M. Arroyo.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vidalarroyo/cs224w-mixed-signals-colab/blob/main/mixed_signals_final.ipynb)

We predict **listener** similarity between electronic-music artists for artists whose listener links are
hidden — the cold-start case. The model may use what DJs did with those artists: who was played in the same
mix. The question is whether the DJ graph helps.

## Run it

Click the badge. It needs a free CPU runtime and about five minutes, and **no account, no Google Drive and no
access to anything private**. The first cell downloads one public bundle from this repository's
[`bundle-v2` release](https://github.com/vidalarroyo/cs224w-mixed-signals-colab/releases/tag/bundle-v2),
checks the whole archive against a SHA-256 pinned in the notebook *before* opening it, and then checks every
file inside against the frozen experiment record before loading it.

What it then does:

1. Rebuilds the two-relation message-passing graph and asserts it is edge-for-edge the graph the frozen
   pipeline built.
2. Writes the R-GCN encoder and the symmetric pair scorer out in plain PyTorch Geometric and matches them
   against the pipeline's own model to 1e-5 on embeddings and 1e-4 on scores.
3. Re-scores all 15 selected checkpoints and reproduces the headline table and the paired DJ-lift contrasts.
   Re-scored values match the saved ones **within the 0.001 tolerance the notebook asserts** — not bit for
   bit, which is expected across CPU types and library versions.
4. Shows a with-DJ-links versus without-DJ-links recommendation example.
5. Reproduces the popularity breakdown: the whole DJ-edge gain comes from artists outside the top 5%.
6. Trains the R-GCN from scratch for 20 epochs so the cold-start training loop is visible.

## The bundle

[`Colab_Bundle_v2.zip`](https://github.com/vidalarroyo/cs224w-mixed-signals-colab/releases/download/bundle-v2/Colab_Bundle_v2.zip)
— 34.5 MB, 41 files, SHA-256 `ead09895fce2dfa8ac6390c7d4c7952b6055f6bae86191dc586f0ca1ee072a03`.

| In the bundle | What it is |
|---|---|
| `prepared.pkl` | the frozen graph (10,417 artists, 335,378 DJ links, 106,674 listener links) and the frozen evaluation protocol |
| `core/R-GCN/{A,B,C}/*/best.pt` | the 15 selected checkpoints: three conditions × five seeds |
| `pipeline/*.py` | the six frozen pipeline sources the notebook imports |
| `results/` | every frozen result table and training curve behind the blog post |
| `MANIFEST.sha256` | a SHA-256 for each of the above |

Nothing else is in it: no credentials, no personal data, no raw source dumps.

## Data sources

| Source | Licence |
|---|---|
| Raveform (DJ mixes, from MixesDB) | CC BY 4.0 |
| ListenBrainz (similar artists) | CC0 |
| MusicBrainz (identifiers, genre tags) | CC0 core; genre tags CC BY-NC-SA 3.0 |
| Discogs (release styles) | CC0 |

All four were frozen on 6 November 2026 with a SHA-256 recorded for every file.

## What is not here

This repository is the submission artifact only: one notebook and one data bundle. The research repository —
raw data fetchers, tuning runs, figure scripts, drafts — stays private and is not needed to run anything here.
