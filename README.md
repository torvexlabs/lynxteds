# LynxTEDS

[![Build](https://github.com/torvexlabs/lynxteds/actions/workflows/wheels.yml/badge.svg)](https://github.com/torvexlabs/lynxteds/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/lynxteds.svg)](https://pypi.org/project/lynxteds/)
[![Python](https://img.shields.io/badge/python-3.10%20to%203.14-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/github/license/torvexlabs/lynxteds.svg)](https://github.com/torvexlabs/lynxteds/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739230.svg)](https://doi.org/10.5281/zenodo.24739230)

LynxTEDS computes TEDS and TEDS-S, the tree edit distance scores used to evaluate table recognition. It returns the same
scores as the official IBM implementation, 78 times faster for TEDS-S and 724 times faster for TEDS on the benchmarks below.

## Description

TEDS (Zhong et al., 2020) compares a predicted table with its ground truth as two HTML trees. It is the standard metric for
table recognition. The official implementation is `src/metric.py` in IBM's PubTabNet repository. It computes the tree edit
distance in pure Python, so scoring a benchmark takes minutes for the structure alone (TEDS-S) and tens of minutes with the
cell text (TEDS).

LynxTEDS builds the same trees and computes the same distance with a compiled kernel:

1. The scores are those of the official IBM implementation: TEDS-S to the last bit, TEDS within floating point rounding
   (see [Benchmark](#benchmark)).
2. It keeps the interface of the official `TEDS` class, so existing evaluation code changes one import.
3. It needs NumPy, RapidFuzz and lxml. Nothing is compiled on the user's machine.

## Requirements

- Python 3.10 or later

## Installation

```bash
pip install lynxteds
```

There are pre-built wheels for Windows, Linux (x86-64 and ARM64) and macOS (Intel and Apple silicon). On a platform without a
wheel, LynxTEDS warns once and uses a pure Python kernel, which gives the same scores but is much slower.

## Usage

Two functions cover the common case:

```python
from lynxteds import teds, teds_s

teds(pred_html, true_html)          # structure and cell text, 0..1
teds_s(pred_html, true_html)        # structure and spans only (TEDS-S)
```

The `TEDS` class has the interface of the official class:

```python
from lynxteds import TEDS           # instead of: from metric import TEDS

scorer = TEDS(structure_only=False, n_jobs=8)
scorer.evaluate(pred_html, true_html)
scorer(pred_html, true_html)                           # the same as evaluate
scorer.batch_evaluate(pred_json, true_json)            # {name: html} against {name: {"html": html}} -> {name: score}
scorer.batch_evaluate_html(pred_htmls, true_htmls)     # two lists, pair by pair -> a list of scores
```

From the command line, with the file format of the official code:

```bash
lynxteds pred.json true.json              # TEDS
lynxteds pred.json true.json --structure  # TEDS-S
```

Two things to keep in mind:

- LynxTEDS scores the HTML it is given, as the official code does. A benchmark that normalises the HTML before TEDS
  (OmniDocBench, for example) should keep doing that before calling LynxTEDS.
- `n_jobs` above 1 starts worker processes. On Windows and macOS, call it under `if __name__ == "__main__":`.

## A note on empty tables

The TEDS formula divides by the number of nodes of the larger table. When both tables are empty that number is zero, and the
official code raises a `ZeroDivisionError`. LynxTEDS returns 1 for that pair, because the two tables are identical:

```python
from lynxteds import teds_s

empty = "<html><body><table></table></body></html>"
teds_s(empty, empty)                # 1.0
```

An empty table against a table with content scores 0 in both implementations. This is the only known input on which
LynxTEDS behaves differently from the official code.

## Benchmark

The two tables compare LynxTEDS with the official IBM implementation on the same tables. The predictions come from one table
recogniser and the ground truth from each dataset. Times are in seconds, with minutes in brackets, on one laptop
(Ryzen 9 6900HS, 10 processes). They cover the scoring only; starting the 10 processes adds about 0.7 s.

TEDS-S (structure only):

| benchmark | tables | official IBM | LynxTEDS | speed-up | scores equal to the official |
|---|---|---|---|---|---|
| FinTabNet.c test | 9,289 | 67.6 s (1.1 min) | 1.0 s | ~68x | 9,289 of 9,289 |
| OmniDocBench tables | 665 | 16.4 s | 0.2 s | ~82x | 665 of 665 |
| PubTabNet val | 9,115 | 137.7 s (2.3 min) | 1.6 s | ~86x | 9,115 of 9,115 |
| MUSTARD | 1,429 | 4.8 s | 0.1 s | ~48x | 1,429 of 1,429 |
| **all** | **20,498** | **226.5 s (3.8 min)** | **2.9 s** | **78x** | **20,498 of 20,498, to the last bit** |

TEDS (structure and cell text):

| benchmark | tables | official IBM | LynxTEDS | speed-up | scores equal to the official |
|---|---|---|---|---|---|
| FinTabNet.c test | 9,289 | 1,966.5 s (32.8 min) | 2.3 s | ~859x | 9,289 of 9,289 |
| PubTabNet val | 6,942 | 1,249.9 s (20.8 min) | 2.2 s | ~580x | 6,942 of 6,942 |
| **all** | **16,231** | **3,216.4 s (53.6 min)** | **4.4 s** | **724x** | **16,231 of 16,231** (largest difference 3e-14) |

The per-benchmark times are rounded, so those ratios are approximate. In one process, on 1,000 random tables, TEDS-S takes
70.8 ms per table with the official code and 0.71 ms with LynxTEDS. The two tables were measured with version 0.1.0;
version 0.2.0 gives the same scores at the same speed.

For scale: a reinforcement learning run that uses TEDS as its reward (GRPO, for example) scores millions of tables. On the
same laptop, with 10 processes:

| 3.5 million scorings | official code (estimated) | LynxTEDS 0.2.0 (measured) |
|---|---|---|
| TEDS-S | about 10 hours | 5.8 minutes |
| TEDS and TEDS-S together | about 4.6 days | 19.6 minutes |

The official times are estimates from its measured time per table (for the second row, through OmniDocBench's scorer).

## How it works

The trees are those of the official code. Every element under the table is a node. A cell carries its `colspan` and
`rowspan` and, for TEDS, its tokens (each tag is one token, the text is one token per character). Renaming a node costs 1
when the tag or the spans differ. Otherwise it costs 0 for TEDS-S and, for two cells in TEDS, the Levenshtein distance of
their tokens divided by the longer length. The score is 1 minus the distance divided by the number of nodes of the larger
tree.

LynxTEDS computes that distance with Zhang and Shasha's algorithm on post-order arrays, compiled with Cython, and compares
the cell texts with RapidFuzz. A pair of very large tables needs (nodes of one) x (nodes of the other) numbers in memory.

The test suite compares LynxTEDS with IBM's code on random tables, with and without text and with `ignore_nodes`.

## Citation

```bibtex
@software{sibisrinivas2026lynxteds,
  author = {Sibisrinivas, B.},
  title  = {LynxTEDS},
  year   = {2026},
  doi    = {10.5281/zenodo.24739230},
  url    = {https://github.com/torvexlabs/lynxteds}
}
```

The metric:

```bibtex
@inproceedings{zhong2020image,
  title     = {Image-based table recognition: data, model, and evaluation},
  author    = {Zhong, Xu and ShafieiBavani, Elaheh and Jimeno Yepes, Antonio},
  booktitle = {European Conference on Computer Vision},
  year      = {2020}
}
```

## License

LynxTEDS is written by B. Sibisrinivas and released under the Apache License 2.0. The metric is TEDS by Xu Zhong, Elaheh
ShafieiBavani and Antonio Jimeno Yepes, and the scores are those of IBM's official code (Apache License 2.0). See
[NOTICE](https://github.com/torvexlabs/lynxteds/blob/main/NOTICE).
