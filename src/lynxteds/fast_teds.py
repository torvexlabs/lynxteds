"""The trees and the distance.

A page becomes the tree the official scorer builds (PubTabNet's src/metric.py): every element under the table, a `td` with its colspan and rowspan
(and, for TEDS with text, its tokens: tags as one token each, text as single characters). The tree edit distance is computed exactly by
Zhang-Shasha's dynamic program on post-order arrays, compiled ahead of time (`_kernel`, Cython): unit insert and delete; rename 1 when the tag
or the spans differ, else 0 for TEDS-S and, for two cells, the Levenshtein distance of their tokens over the longer length (rapidfuzz, compiled).
The score is the official formula, 1 - distance / max(nodes of either table).
"""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np
from lxml import etree, html
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

_FORCED = os.environ.get("LYNXTEDS_KERNEL") == "python"         # for tests: use the plain-Python kernel on purpose
try:
    if _FORCED:
        raise ImportError("LYNXTEDS_KERNEL=python")
    from ._kernel import distance_s, distance_w                # the compiled kernel
    KERNEL = "compiled"
except ImportError:                                            # no wheel for this platform: the same program in plain Python
    import warnings

    from ._pure import distance as _pure_distance

    KERNEL = "python"
    if not _FORCED:
        warnings.warn("lynxteds: the compiled kernel is missing, using the plain-Python kernel (the same scores, far slower)",
                      RuntimeWarning, stacklevel=2)

    def distance_s(lab1, l1, kr1, lab2, l2, kr2):
        """the structure distance: rename 0 or 1"""
        return _pure_distance(lab1.tolist(), l1.tolist(), kr1.tolist(), lab2.tolist(), l2.tolist(), kr2.tolist())

    def distance_w(lab1, l1, kr1, t1, lab2, l2, kr2, t2, cost):
        """the distance with text: two cells with the same spans cost their texts' normalised Levenshtein distance"""
        return _pure_distance(lab1.tolist(), l1.tolist(), kr1.tolist(), lab2.tolist(), l2.tolist(), kr2.tolist(),
                              t1.tolist(), t2.tolist(), cost.tolist())

_LABEL: dict = {}


def _label(tag, cs, rs) -> int:
    k = (tag, cs, rs)
    v = _LABEL.get(k)
    if v is None:
        v = _LABEL[k] = len(_LABEL)
    return v


def _tokens(node, out: list) -> None:
    """the official tokenize(): tags as one token, text as single characters"""
    out.append("<%s>" % node.tag)
    if node.text is not None:
        out.extend(node.text)
    for n in list(node):
        _tokens(n, out)
    if node.tag != "unk":
        out.append("</%s>" % node.tag)
    if node.tag != "td" and node.tail is not None:
        out.extend(node.tail)


def _tree(root, words: bool):
    """post-order arrays: labels, the leftmost leaf of each node, the keyroots; with words, each node's text id (-1 = not a cell) and the texts"""
    lab, left, txt, seen, texts = [], [], [], {}, []
    stack = [(root, iter([]) if root.tag == "td" else iter(list(root)), [-1])]
    while stack:
        node, it, first = stack[-1]
        child = next(it, None)
        if child is not None:
            stack.append((child, iter([]) if child.tag == "td" else iter(list(child)), [-1]))
            continue
        stack.pop()
        i = len(lab)
        if node.tag == "td":
            lab.append(_label("td", int(node.attrib.get("colspan", "1")), int(node.attrib.get("rowspan", "1"))))
            if words:
                t: list = []
                _tokens(node, t)
                t = tuple(t[1:-1])
                k = seen.get(t)
                if k is None:
                    k = seen[t] = len(texts)
                    texts.append(t)
                txt.append(k)
        else:
            lab.append(_label(node.tag, None, None))
            if words:
                txt.append(-1)
        left.append(i if first[0] < 0 else first[0])
        if stack and stack[-1][2][0] < 0:
            stack[-1][2][0] = left[i]
    last = {}
    for i, lf in enumerate(left):
        last[lf] = i
    arrays = (np.asarray(lab, np.int64), np.asarray(left, np.int64), np.asarray(sorted(last.values()), np.int64))
    return arrays + ((np.asarray(txt, np.int64), texts) if words else ())


def parse(page: str, words: bool, ignore_nodes: Sequence[str] | None = None):
    """-> (tree arrays, nodes as the official counts them), or None when the page has no table in its body"""
    t = html.fromstring(page, parser=html.HTMLParser(remove_comments=True, encoding="utf-8")).xpath("body/table")
    if not t:
        return None
    t = t[0]
    if ignore_nodes:
        etree.strip_tags(t, *ignore_nodes)
    return _tree(t, words), len(t.xpath(".//*"))


def text_costs(ta, tb) -> np.ndarray:
    """the official normalized_distance of every pair of cell texts, as a matrix (two empty cells: 0)"""
    ids: dict = {}
    enc = []
    for t in list(ta) + list(tb):
        s = []
        for tok in t:
            c = ids.get(tok)
            if c is None:
                c = ids[tok] = chr(0xF0000 + len(ids))          # one private-use character per token
            s.append(c)
        enc.append("".join(s))
    a, b = enc[:len(ta)], enc[len(ta):]
    d = cdist(a, b, scorer=Levenshtein.distance, dtype=np.int32).astype(np.float64)
    la = np.array([len(x) for x in a])[:, None]
    lb = np.array([len(x) for x in b])[None, :]
    m = np.maximum(la, lb)
    return np.where(m > 0, d / np.where(m > 0, m, 1), 0.0)


def score_s(pred: str, true: str, ignore_nodes=None) -> float:
    if (not pred) or (not true):
        return 0.0
    p, t = parse(pred, False, ignore_nodes), parse(true, False, ignore_nodes)
    if p is None or t is None:
        return 0.0
    (a, la, ka), na = p
    (b, lb, kb), nb = t
    if len(a) == len(b) and np.array_equal(a, b) and np.array_equal(la, lb):
        return 1.0                                             # the same tree: distance 0
    return 1.0 - float(distance_s(a, la, ka, b, lb, kb)) / max(na, nb)


def score_w(pred: str, true: str, ignore_nodes=None) -> float:
    if (not pred) or (not true):
        return 0.0
    if pred == true:
        return 1.0 if parse(true, False, ignore_nodes) is not None else 0.0
    p, t = parse(pred, True, ignore_nodes), parse(true, True, ignore_nodes)
    if p is None or t is None:
        return 0.0
    (a, la, ka, xa, ta), na = p
    (b, lb, kb, xb, tb), nb = t
    cost = text_costs(ta, tb) if ta and tb else np.zeros((max(len(ta), 1), max(len(tb), 1)))
    return 1.0 - float(distance_w(a, la, ka, xa, b, lb, kb, xb, cost)) / max(na, nb)
