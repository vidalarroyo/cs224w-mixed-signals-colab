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
| `results/` | every frozen result table and training curve from the baseline experiment (not the integration arms -- those are in `integration-repro-v2`) |
| `MANIFEST.sha256` | a SHA-256 for each of the above |

Nothing else is in it: no credentials, no personal data, no raw source dumps.

## Three extensions, integrated

> **Scope — read this before the table.** The notebook above reproduces the **frozen
> baseline experiment only**: 15 checkpoints, R-GCN conditions A / B / C × seeds 0–4.
> **It reproduces none of the results in this section.** They come from a separate
> package, [`integration-repro-v2`](https://github.com/vidalarroyo/cs224w-mixed-signals-colab/releases/tag/integration-repro-v2),
> described below. The table here is a summary, not something the notebook computes.

Three extensions were built on top of the baseline — negative sampling and curriculum
(Track 1), model and optimizer (Track 2), data cleaning (Track 3) — and merged into one
codebase, extension `0.3.0`, which supports all three tracks' selected settings at once.

| track | selected setting | validation Recall@50 | test Recall@50 |
|---|---|---:|---:|
| 1 — negative sampling | **uniform** (no consistent ordering benefit detected) | 0.26589 | 0.22623 |
| 2 — model and optimizer | lr 1e-3, weight decay 1e-3, 2 steps/epoch | 0.28097 | 0.24331 |
| 3 — data cleaning | transform `c1x_c3x_k20` | 0.29188 | 0.25113 |
| **all three together** | Track 1 uniform + Track 2 + Track 3 | **0.29868** | **0.26171** |

Means over seeds 0–4, from the 25 checkpoints in the integration package. A fifth arm, the
step-matched control, is described below the table rather than shown in it. The full
integration beats the baseline by **3.55 percentage points of test Recall@50, positive in
5 of 5 paired seeds**. Because Track 1's selected setting
*is* uniform sampling, which is the baseline, the "Track 2 + 3" configuration **is** all
three tracks' selected settings — there is no separate fourth arm to run.

The winner was chosen on **validation alone**, under a rule fixed in writing before any run
started, and frozen before the test split was read. Test was then scored **once**, from the
checkpoints validation had already picked, with no retraining. A fifth arm ran the baseline
at twice the optimizer updates and nothing else changed, to check that Track 2's gain was
not simply more training; that control did not improve on the baseline.

### The integration reproduction package

[`Integration_Repro_v2.zip`](https://github.com/vidalarroyo/cs224w-mixed-signals-colab/releases/download/integration-repro-v2/Integration_Repro_v2.zip)
— 53.2 MB, 86 files, SHA-256 `26c7981c3e9dae6516632139079c0f5c416ae6932a72dc04aaeafea6e6415e75`.

```
unzip Integration_Repro_v2.zip -d integration_repro
cd integration_repro && python3 reproduce.py
```

v2 is v1 with a stricter `reproduce.py` and a corrected README. Every checkpoint, table and
hash inside it is byte-identical to v1; what changed is that the script now refuses an
unrecognised `--arm` instead of reporting success for work it skipped, fails if it compared
nothing, and checks all thirteen stored test metrics per run rather than Recall@50 alone.
[`integration-repro-v1`](https://github.com/vidalarroyo/cs224w-mixed-signals-colab/releases/tag/integration-repro-v1) stays published with its original
hash; it was not rebuilt or replaced.

| In the package | What it is |
|---|---|
| `shared_analysis/extension/` | the merged extension, `0.3.0` |
| `extensions/data/`, `extensions/configs/sweeps/` | Track 3's cleaning rules; Track 2's selected settings |
| `shared_analysis/runs/integration/` | all **25** integration checkpoints with their run records |
| `data/prepared.pkl`, `data/track3_raw.pkl` | the frozen graph and protocol; Track 3's raw freeze |
| `pipeline/` | the six frozen sources the extension imports |
| `shared_analysis/tables/` | the metric tables the package reproduces |
| `reproduce.py`, `MANIFEST.sha256` | the entry point, and a SHA-256 for every file |

`reproduce.py` rebuilds the graph, applies Track 3's transform where the arm calls for it,
loads each checkpoint and re-scores validation **and** test. Each checkpoint must reproduce
its recorded validation score to within 1e-9 before its test score is read — the same guard
the original scoring used — and the script exits non-zero on any disagreement.

**Exactly what it asserts:** the **validation and test Recall@50 of all 25 checkpoints**, so
50 values, each to within 1e-9. All 50 reproduce. The other test metrics (AUC, AP,
HitRate@50 and the popularity thirds) are recomputed as a side effect and ship in
`integration_test.json`; the script compares Recall@50, but those were checked too —
**325 values, 13 metrics × 25 runs, 0 mismatches at 1e-9**.

**What no script re-derives:** the run telemetry in `integration_matrix.json` —
`mean_optimizer_updates`, `mean_pairs_processed`, `mean_wall_seconds`. Those were recorded
*during* training and cannot be recovered from a checkpoint, so the step-matched control's
update counts are recorded rather than recomputed.

**Every release is kept, and none replaces another.** `bundle-v2` is the frozen baseline
experiment and keeps the SHA-256 the blog post and the notebook cite; `integration-repro-v1`
and `integration-repro-v2` are the three-track integration, which needs different data
(Track 3's raw freeze) and different code (the merged extension). Rebuilding `bundle-v2` to
carry the integration would have invalidated a published hash, and so would rewriting v1 in
place — which is why the script fix shipped as v2 rather than as a new upload under the old
tag.

## Data sources

| Source | Licence |
|---|---|
| Raveform (DJ mixes, from MixesDB) | CC BY 4.0 |
| ListenBrainz (similar artists) | CC0 |
| MusicBrainz (identifiers, genre tags) | CC0 core; genre tags CC BY-NC-SA 3.0 |
| Discogs (release styles) | CC0 |

All four were frozen on 6 November 2026 with a SHA-256 recorded for every file.

## What is not here

This repository is the submission artifact only: one notebook and the data releases listed above. The research repository —
raw data fetchers, tuning runs, figure scripts, drafts — stays private and is not needed to run anything here.

Every file needed to **prepare** the graph, **train** a model and **evaluate** it is public: `pipeline/graph.py`
(preparation), `pipeline/train.py` and `pipeline/models.py` (training), `pipeline/protocol.py` (the frozen split
and the metrics) ship inside every release, and the extension that produced the integration ships inside
`integration-repro-v1` and `integration-repro-v2`.

## Provenance, including one documented gap

The integration runs carry their own fingerprints — merged code signature, data hashes and
protocol fingerprint — in `shared_analysis/tables/integration_provenance.json` inside the
package, and they reproduce exactly from it.

**Track 2 has no historical selection lock.** Its winning settings were read from
`extensions/configs/sweeps/winner.json`, which is not a signed lock against the code that
produced those sweeps, and that branch kept aggregates only — no checkpoints. So Track 2's
*own historical* sweep result cannot be re-verified from a signature by anyone. This was
not fabricated and not back-filled.

It is a documented limitation, **not a blocker**: every number in the integration comes
from the 25 fresh runs in this package, each fingerprinted against the merged code that
actually ran, and each reproducing to within 1e-9.
