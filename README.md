# LynxTEDS

[![Build](https://github.com/torvexlabs/lynxteds/actions/workflows/wheels.yml/badge.svg)](https://github.com/torvexlabs/lynxteds/actions/workflows/wheels.yml)
[![PyPI](https://img.shields.io/pypi/v/lynxteds.svg)](https://pypi.org/project/lynxteds/)
[![Python](https://img.shields.io/badge/python-3.10%20to%203.14-blue.svg)](https://www.python.org)
[![License](https://img.shields.io/github/license/torvexlabs/lynxteds.svg)](https://github.com/torvexlabs/lynxteds/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24739230.svg)](https://doi.org/10.5281/zenodo.24739230)

LynxTEDS is a fast, exact tree edit distance for Python. Change one import and code written for `apted` or `zss` returns the
same distances, 299 times faster than `apted` and 2,522 times faster than `zss` on the benchmark below. It also computes TEDS
and TEDS-S, the scores used to evaluate table recognition, with the scores of IBM's official code, 724 times faster for TEDS
and 78 times faster for TEDS-S.

The tree edit distance is the cheapest way to turn one ordered, labelled tree into another by deleting, inserting and
renaming nodes. It is used to compare syntax trees of code, web pages, sentences and chemical reaction routes, and, as TEDS
(Zhong et al., 2020), a predicted table with its ground truth. The two libraries in wide use, `apted` and `zss`, are
written in pure Python: a pair of trees with a few hundred nodes takes about half a second with `apted` and several
seconds with `zss`.

## Installation

```bash
pip install lynxteds
```

Python 3.10 or later. LynxTEDS needs NumPy, RapidFuzz and lxml; nothing is compiled on your machine. There are pre-built
wheels for Windows, Linux (x86-64 and ARM64) and macOS (Intel and Apple silicon). On a platform without a wheel, LynxTEDS
warns once and uses a pure Python kernel, which gives the same answers but is much slower.

## Change one import

```python
from lynxteds.apted import APTED, Config          # instead of: from apted import APTED, Config
from lynxteds.zss import simple_distance, Node     # instead of: from zss import simple_distance, Node
from lynxteds import TEDS                          # instead of: from metric import TEDS (IBM's PubTabNet code)
```

The rest of the code stays as it is: the same names, the same calls, the same answers. The few known differences are listed
in [Where the answers differ](#where-the-answers-differ).

## Speed

What changing the import gives, on one laptop (Ryzen 9 6900HS):

| Code written for | Before | After | Faster | Same answers |
|---|---|---|---|---|
| `apted` 1.0.3 | 447.8 s (7.5 min) | 1.50 s | **299x** | 780 of 780 pairs |
| `zss` 1.2.0 | 4,255.2 s (70.9 min) | 1.69 s | **2,522x** | 780 of 780 pairs |
| IBM's TEDS | 3,216.4 s (53.6 min) | 4.4 s | **724x** | 16,231 of 16,231 tables |
| IBM's TEDS-S (structure only) | 226.5 s (3.8 min) | 2.9 s | **78x** | 20,498 of 20,498 tables, to the last bit |

The trees are 780 pairs of 20 to 1,500 nodes (code, JSON and web pages), in one process, with the default costs. The tables
come from four table benchmarks (two of them for TEDS), scored with 10 processes. Details in
[Benchmark](#benchmark).

The speed-up grows with the size of the trees:

| Larger tree of each pair (median) | Pairs | `apted` | `lynxteds.apted` | Faster | `zss` | `lynxteds.zss` | Faster |
|---|---|---|---|---|---|---|---|
| about 45 nodes | 600 | 12.9 s | 0.086 s | 151x | 51.0 s | 0.157 s | 325x |
| about 200 to 275 nodes | 150 | 103.9 s (1.7 min) | 0.407 s | 255x | 732.4 s (12.2 min) | 0.457 s | 1,601x |
| about 660 to 990 nodes | 30 | 331.0 s (5.5 min) | 1.00 s | 330x | 3,471.8 s (57.9 min) | 1.07 s | 3,236x |

These times include reading each library's own tree objects. In a separate run, the compiled kernel alone, given the same
pairs already as arrays, took 1.31 s: 341 times faster than `apted` and 3,237 times faster than `zss`.

## Usage

### In place of apted

```python
from lynxteds.apted import APTED, Config          # instead of: from apted import APTED, Config
from lynxteds.apted.helpers import Tree           # instead of: from apted.helpers import Tree

tree1 = Tree.from_text("{a{b}{c}}")
tree2 = Tree.from_text("{a{b{d}}}")

apted = APTED(tree1, tree2)
apted.compute_edit_distance()                     # 2
apted.compute_edit_mapping()                      # [(node of tree1 or None, node of tree2 or None), ...]
```

A `Config` subclass with its own `rename`, `delete`, `insert` and `children` works as it does with `apted`, and so do
`PerEditOperationConfig` and `meta_chained_config`.

### In place of zss

```python
from lynxteds.zss import simple_distance, distance, Node     # instead of: from zss import simple_distance, distance, Node

A = Node("f").addkid(Node("a")).addkid(Node("c"))
B = Node("f").addkid(Node("a")).addkid(Node("d"))

simple_distance(A, B)                             # 1.0
distance(A, B, Node.get_children,
         insert_cost=lambda node: 1, remove_cost=lambda node: 1,
         update_cost=lambda a, b: 0 if a.label == b.label else 1,
         return_operations=True)                  # (1.0, [<Operation Match>, ...])
```

### TEDS and TEDS-S

Two functions cover the common case:

```python
from lynxteds import teds, teds_s

teds(pred_html, true_html)          # structure and cell text, 0..1
teds_s(pred_html, true_html)        # structure and spans only (TEDS-S)
```

The `TEDS` class has the interface of the official class (`src/metric.py` in IBM's PubTabNet repository):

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
- `n_jobs` is used only by `batch_evaluate` and `batch_evaluate_html`: above 1, they split the list over that many worker
  processes (on Windows and macOS, call them under `if __name__ == "__main__":`). `evaluate()` and `scorer(...)` always run in
  the calling process.

### Your own trees

For code that uses neither `apted` nor `zss`, `tree_distance` takes the two roots. A node can be any object: by default its children are
`node.children` and its label is `node.label` (or `node.name`), and two functions say how to read any other type.

```python
from lynxteds import tree_distance, tree_mapping

a = {"tag": "ul", "kids": [{"tag": "li", "kids": []}, {"tag": "li", "kids": []}]}
b = {"tag": "ul", "kids": [{"tag": "li", "kids": []}]}

tree_distance(a, b, children=lambda n: n["kids"], label=lambda n: n["tag"])     # 1
tree_mapping(a, b, children=lambda n: n["kids"], label=lambda n: n["tag"])      # [(node of a or None, node of b or None), ...]
```

`tree_mapping` lists which node became which: `(x, y)` is a node kept or renamed, `(x, None)` a node deleted, `(None, y)` a
node inserted. Every node of both trees appears once, and the cost of the list is the distance.

### Your own costs

By default an insertion costs 1, a deletion costs 1 and a rename costs 1 when the labels differ. Each of the three can be a
function of the node (or of the two nodes):

```python
tree_distance(a, b,
              insert_cost=lambda node: 2,
              delete_cost=lambda node: 2,
              rename_cost=lambda x, y: 0 if x.label == y.label else 3)
```

The result is an `int` when every cost is a whole number and a `float` otherwise. With the default costs the whole
computation runs in the compiled kernel. A cost function written in Python is called for every node and for every pair of
nodes before the kernel runs, so that time remains: see [Benchmark](#benchmark).

## Where the answers differ

With the default costs, with one cost per kind of edit (`PerEditOperationConfig`, or a `Config` whose `delete`, `insert` and
`rename` do not depend on the node they are given) and for TEDS, the answers are those of `apted`, `zss` and IBM's code, and
the tests compare them on every wheel. `apted`'s distance and its list of matched nodes are reproduced pair for pair; TEDS-S
to the last bit and TEDS within floating point rounding. `zss`'s distance and its list of operations are reproduced in every
case measured, including its habit of keeping only the last operation of a run of removals or insertions at the start of a
forest (`tree_mapping` gives the whole edit).

The known differences are below; in each, LynxTEDS gives a correct answer.

| Case | `apted` 1.0.3 or IBM's TEDS | LynxTEDS | What it means |
|---|---|---|---|
| `apted` with costs that differ from node to node | can return more than the minimum | returns the minimum, as `zss` does | on such pairs the distance can come out lower; it is the correct one |
| `apted`, `meta_chained_config`: the list of matched nodes | one of the cheapest lists | a cheapest list, the same one on about two pairs in three | the same distance; when several lists are equally cheap, another one may be given |
| `apted`, `meta_chained_config`: the printed distance | `20.0`, and `20` on about one pair in sixty | always `20.0` | the same value |
| `apted`, the `spf` argument and `compute_edit_distance_spf_test` | choose the internal strategy | accepted; there is one algorithm | the same distance |
| TEDS of two empty tables | `ZeroDivisionError` | 1.0 | no crash: the two tables are identical |

The TEDS formula divides by the number of nodes of the larger table, which is zero when both tables are empty. An empty table
against a table with content scores 0 in both implementations.

## Benchmark

All times are on one laptop (Ryzen 9 6900HS). Minutes are in brackets.

### Trees

The trees are not tables: the syntax tree of every function in Python 3.12's standard library (code), the JSON files of a
benchmark suite (json) and the pages of Python's HTML documentation (web). Each set has 260 pairs of 20 to 1,500 nodes, half
of them two different trees and half a tree against an edited copy. One process, default costs (insert 1, delete 1, rename 1
when the labels differ), each library's own tree objects built before the clock.

| trees | pairs | `apted` 1.0.3 | `lynxteds.apted` | faster | `zss` 1.2.0 | `lynxteds.zss` | faster | distances equal |
|---|---|---|---|---|---|---|---|---|
| code | 260 | 110.8 s (1.8 min) | 0.52 s | ~212x | 1,314.0 s (21.9 min) | 0.52 s | ~2,518x | 260 of 260 |
| json | 260 | 156.8 s (2.6 min) | 0.42 s | ~374x | 1,098.9 s (18.3 min) | 0.61 s | ~1,814x | 260 of 260 |
| web | 260 | 180.2 s (3.0 min) | 0.56 s | ~324x | 1,842.4 s (30.7 min) | 0.56 s | ~3,294x | 260 of 260 |
| **all** | **780** | **447.8 s (7.5 min)** | **1.50 s** | **299x** | **4,255.2 s (70.9 min)** | **1.69 s** | **2,522x** | **780 of 780** |

The calls are `APTED(a, b).compute_edit_distance()` and `simple_distance(a, b, label_dist=...)` with a 0 / 1 label function.
`zss` calls that Python function for every pair of nodes; the stand-in calls it once for each distinct pair of labels, which
gives the same costs because `simple_distance`'s costs depend on the labels only. When every answer it gets is 0 for the same
label and 1 otherwise, it then uses the faster kernel for unit costs; any other answer keeps the cost tables.

`tree_distance` on the same 780 pairs takes 1.56 s: 288 times faster than `apted` and 2,733 times faster than `zss`.

With cost functions written in Python (630 of the pairs; delete 2, insert 3, rename 1), LynxTEDS takes 0.8 s, `apted` 34.0 s
and `zss` 131.3 s (2.2 min): about 44 and 171 times faster. The remaining time is the calls to the cost functions.

### TEDS

The two tables compare LynxTEDS with the official IBM implementation on the same tables, with 10 processes. The predictions
come from one table recogniser and the ground truth from each dataset. The times cover the scoring only; starting the 10
processes adds about 0.7 s.

TEDS-S (structure only):

| benchmark | tables | official IBM | LynxTEDS | faster | scores equal to the official |
|---|---|---|---|---|---|
| FinTabNet.c test | 9,289 | 67.6 s (1.1 min) | 1.0 s | ~68x | 9,289 of 9,289 |
| OmniDocBench tables | 665 | 16.4 s | 0.2 s | ~82x | 665 of 665 |
| PubTabNet val | 9,115 | 137.7 s (2.3 min) | 1.6 s | ~86x | 9,115 of 9,115 |
| MUSTARD | 1,429 | 4.8 s | 0.1 s | ~48x | 1,429 of 1,429 |
| **all** | **20,498** | **226.5 s (3.8 min)** | **2.9 s** | **78x** | **20,498 of 20,498, to the last bit** |

TEDS (structure and cell text):

| benchmark | tables | official IBM | LynxTEDS | faster | scores equal to the official |
|---|---|---|---|---|---|
| FinTabNet.c test | 9,289 | 1,966.5 s (32.8 min) | 2.3 s | ~859x | 9,289 of 9,289 |
| PubTabNet val | 6,942 | 1,249.9 s (20.8 min) | 2.2 s | ~580x | 6,942 of 6,942 |
| **all** | **16,231** | **3,216.4 s (53.6 min)** | **4.4 s** | **724x** | **16,231 of 16,231** (largest difference 3e-14) |

The per-benchmark times are rounded, so those ratios are approximate. In one process, on 1,000 random tables, TEDS-S takes
70.8 ms per table with the official code and 0.71 ms with LynxTEDS. The two tables were measured with version 0.1.0;
later versions give the same scores at the same speed.

For scale: a reinforcement learning run that uses TEDS as its reward (GRPO, for example) scores millions of tables. On the
same laptop, with 10 processes:

| 3.5 million scorings | official code (estimated) | LynxTEDS (measured) |
|---|---|---|
| TEDS-S | about 10 hours | 5.8 minutes |
| TEDS and TEDS-S together | about 4.6 days | 19.6 minutes |

The official times are estimates from its measured time per table (for the second row, through OmniDocBench's scorer).

## How it works

LynxTEDS computes the distance with Zhang and Shasha's algorithm on post-order arrays, compiled with Cython. The trees are
read without recursion, so a very deep tree is not a problem. A pair of very large trees needs (nodes of one) x (nodes of
the other) numbers in memory. The list of matched nodes is read back from the same tables.

For TEDS the trees are those of the official code. Every element under the table is a node. A cell carries its `colspan` and
`rowspan` and, for TEDS, its tokens (each tag is one token, the text is one token per character). Renaming a node costs 1
when the tag or the spans differ. Otherwise it costs 0 for TEDS-S and, for two cells in TEDS, the Levenshtein distance of
their tokens (computed with RapidFuzz) divided by the longer length. The score is 1 minus the distance divided by the number
of nodes of the larger tree.

The test suite compares LynxTEDS with `apted`, with `zss` and with IBM's code on random trees and tables, and every wheel is
tested on it before it is published.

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

The algorithm and the metric:

```bibtex
@article{zhang1989simple,
  title   = {Simple fast algorithms for the editing distance between trees and related problems},
  author  = {Zhang, Kaizhong and Shasha, Dennis},
  journal = {SIAM Journal on Computing},
  volume  = {18},
  number  = {6},
  pages   = {1245--1262},
  year    = {1989}
}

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

`lynxteds.apted` and `lynxteds.zss` are written from the documented behaviour of `apted` (by João Felipe Pimentel, a Python
port of APTED by Mateusz Pawlik and Nikolaus Augsten) and `zss` (by Tim Henderson and Steve Johnson). They contain none of
their code.
