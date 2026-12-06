"""General trees: the edit distance of any two ordered, labelled trees, and the list of which node matched which.

    from lynxteds import tree_distance, tree_mapping
    tree_distance(a, b)                                  # unit costs: insert 1, delete 1, rename 1 when the labels differ
    tree_distance(a, b, children=f, label=g)             # how to read a node of your own tree type
    tree_distance(a, b, insert_cost=f, delete_cost=g, rename_cost=h)     # your own costs, each a function of the node(s)
    tree_mapping(a, b)                                   # [(node of a or None, node of b or None), ...]; its cost is the distance

The distance is exact: Zhang and Shasha's dynamic program on post-order arrays, the same compiled kernel as TEDS. A node is any
object; by default its children are `node.children` and its label is `node.label` (or `node.name`).
"""
from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

from . import fast_teds

if fast_teds.KERNEL == "compiled":
    from ._kernel import distance_c as _distance_c
    from ._kernel import forest_c as _forest_c

    def _forest(s: "_Solved", i: int, j: int):
        """the forest distances of the subtrees rooted at node i and node j (a table read as fd[x][y])"""
        if s.fd is None:
            s.fd = np.zeros((len(s.nodes1) + 1, len(s.nodes2) + 1), np.float64)
        _forest_c(i, j, s.l1, s.l2, s.dele, s.ins, s.ren, s.td, s.fd)
        return s.fd
else:                                                             # no compiled kernel: the same program in plain Python
    from ._pure import distance_c as _pure_c
    from ._pure import forest_c as _pure_forest

    def _distance_c(l1, kr1, l2, kr2, dele, ins, ren, td):
        rows = td.tolist()
        value = _pure_c(l1.tolist(), kr1.tolist(), l2.tolist(), kr2.tolist(), dele.tolist(), ins.tolist(), ren.tolist(), rows)
        td[:] = rows
        return value

    def _forest(s: "_Solved", i: int, j: int):
        if s.fd is None:
            s.fd = (s.l1.tolist(), s.l2.tolist(), s.dele.tolist(), s.ins.tolist(), s.ren.tolist(), s.td.tolist())
        return _pure_forest(i, j, *s.fd)

__all__ = ["tree_distance", "tree_mapping"]


def _children(node) -> Iterable:
    return getattr(node, "children", None) or ()


def _label(node) -> Any:
    try:
        return node.label
    except AttributeError:
        return node.name


def _postorder(root, children: Callable[[Any], Iterable]):
    """the nodes in post-order, the leftmost leaf of each node, the keyroots (ascending); no recursion, so any depth"""
    nodes, left = [], []
    stack = [(root, iter(children(root)), [-1])]
    while stack:
        node, it, first = stack[-1]
        child = next(it, None)
        if child is not None:
            stack.append((child, iter(children(child)), [-1]))
            continue
        stack.pop()
        i = len(nodes)
        nodes.append(node)
        left.append(i if first[0] < 0 else first[0])
        if stack and stack[-1][2][0] < 0:
            stack[-1][2][0] = left[i]
    last = {}
    for i, lf in enumerate(left):
        last[lf] = i
    return nodes, np.asarray(left, np.int64), np.asarray(sorted(last.values()), np.int64)


def _label_ids(labels1: list, labels2: list):
    """the same integer for equal labels, or None when a label cannot be hashed"""
    seen: dict = {}
    try:
        ids1 = [seen.setdefault(x, len(seen)) for x in labels1]
        ids2 = [seen.setdefault(x, len(seen)) for x in labels2]
    except TypeError:
        return None
    return np.asarray(ids1, np.int64), np.asarray(ids2, np.int64)


def _costs(nodes1, nodes2, label, insert_cost, delete_cost, rename_cost):
    """the three cost tables, and whether every cost the caller gave is a whole number"""
    whole = True
    if delete_cost is None:
        dele = np.ones(len(nodes1), np.float64)
    else:
        raw = [delete_cost(n) for n in nodes1]
        whole = whole and all(isinstance(v, int) for v in raw)
        dele = np.asarray(raw, np.float64)
    if insert_cost is None:
        ins = np.ones(len(nodes2), np.float64)
    else:
        raw = [insert_cost(n) for n in nodes2]
        whole = whole and all(isinstance(v, int) for v in raw)
        ins = np.asarray(raw, np.float64)
    if rename_cost is None:
        labels1, labels2 = [label(n) for n in nodes1], [label(n) for n in nodes2]
        ids = _label_ids(labels1, labels2)
        if ids is not None:
            ren = (ids[0][:, None] != ids[1][None, :]).astype(np.float64)
        else:
            ren = np.asarray([[0.0 if a == b else 1.0 for b in labels2] for a in labels1], np.float64)
    else:
        raw = [[rename_cost(a, b) for b in nodes2] for a in nodes1]
        whole = whole and all(isinstance(v, int) for row in raw for v in row)
        ren = np.asarray(raw, np.float64)
    return np.ascontiguousarray(dele), np.ascontiguousarray(ins), np.ascontiguousarray(ren), whole


class _Solved:
    """two trees with their cost tables and the distance of every pair of subtrees"""

    __slots__ = ("nodes1", "nodes2", "l1", "l2", "dele", "ins", "ren", "td", "whole", "value", "fd")

    def __init__(self, a, b, children, label, insert_cost, delete_cost, rename_cost):
        self.nodes1, self.l1, kr1 = _postorder(a, children)
        self.nodes2, self.l2, kr2 = _postorder(b, children)
        self.dele, self.ins, self.ren, self.whole = _costs(self.nodes1, self.nodes2, label, insert_cost, delete_cost, rename_cost)
        self._fill(kr1, kr2)

    def _fill(self, kr1, kr2):
        self.td = np.zeros((len(self.nodes1), len(self.nodes2)), np.float64)
        self.value = _distance_c(self.l1, kr1, self.l2, kr2, self.dele, self.ins, self.ren, self.td)
        self.fd = None

    @classmethod
    def from_tables(cls, read1, read2, dele, ins, ren, whole: bool) -> "_Solved":
        """solved from the trees as `_postorder` read them and cost tables given ready"""
        s = cls.__new__(cls)
        (s.nodes1, s.l1, kr1), (s.nodes2, s.l2, kr2) = read1, read2
        s.dele, s.ins = np.ascontiguousarray(dele, np.float64), np.ascontiguousarray(ins, np.float64)
        s.ren, s.whole = np.ascontiguousarray(ren, np.float64), whole
        s._fill(kr1, kr2)
        return s


def _unit_distance(a, b, children, label):
    """the distance under unit costs through the integer kernel, or None when a label cannot be hashed"""
    nodes1, l1, kr1 = _postorder(a, children)
    nodes2, l2, kr2 = _postorder(b, children)
    ids = _label_ids([label(n) for n in nodes1], [label(n) for n in nodes2])
    if ids is None:
        return None
    return int(fast_teds.distance_s(ids[0], l1, kr1, ids[1], l2, kr2))


def tree_distance(a, b, *, children: Callable[[Any], Iterable] | None = None, label: Callable[[Any], Any] | None = None,
                  insert_cost: Callable[[Any], float] | None = None, delete_cost: Callable[[Any], float] | None = None,
                  rename_cost: Callable[[Any, Any], float] | None = None):
    """The edit distance from tree `a` to tree `b` (their roots): the cheapest way to turn one into the other by deleting
    nodes of `a`, inserting nodes of `b` and renaming.

    children      children(node) -> the node's children in order (default: node.children)
    label         label(node) -> what makes two nodes equal (default: node.label, else node.name); used when rename_cost is not given
    insert_cost   insert_cost(node of b) -> cost (default 1)
    delete_cost   delete_cost(node of a) -> cost (default 1)
    rename_cost   rename_cost(node of a, node of b) -> cost (default: 0 when the labels are equal, else 1)

    Returns an int when every cost is a whole number, else a float.
    """
    children = children or _children
    label = label or _label
    if insert_cost is None and delete_cost is None and rename_cost is None:
        value = _unit_distance(a, b, children, label)             # unit costs: the integer kernel of TEDS-S
        if value is not None:
            return value
    s = _Solved(a, b, children, label, insert_cost, delete_cost, rename_cost)
    return int(round(s.value)) if s.whole else float(s.value)


def tree_mapping(a, b, *, children: Callable[[Any], Iterable] | None = None, label: Callable[[Any], Any] | None = None,
                 insert_cost: Callable[[Any], float] | None = None, delete_cost: Callable[[Any], float] | None = None,
                 rename_cost: Callable[[Any, Any], float] | None = None) -> list:
    """Which node of `a` became which node of `b` in a cheapest edit, with the arguments of tree_distance.

    Returns a list of pairs: (x, y) = node x of `a` became node y of `b` (a rename, free when the labels are equal),
    (x, None) = x was deleted, (None, y) = y was inserted. Every node of each tree appears once, and the summed cost of the
    list is tree_distance(a, b). When several lists are equally cheap, the one found by walking back from the end is given,
    trying "deleted" first, then "inserted", then "matched".
    """
    return _walk(_Solved(a, b, children or _children, label or _label, insert_cost, delete_cost, rename_cost))


def _walk(s: _Solved) -> list:
    """the list of pairs, walked back from the end: "deleted" first, then "inserted", then "matched"; a pair of subtrees is
    put aside and walked later, the last put aside first"""
    nodes1, nodes2 = s.nodes1, s.nodes2
    l1, l2, dele, ins = s.l1.tolist(), s.l2.tolist(), s.dele.tolist(), s.ins.tolist()
    out = []
    aside = [(len(nodes1) - 1, len(nodes2) - 1)]                  # pairs of subtrees still to walk; the last put aside is walked first
    while aside:
        i, j = aside.pop()
        il, jl = l1[i], l2[j]
        fd = _forest(s, i, j)
        x, y = i - il + 1, j - jl + 1
        while x > 0 or y > 0:
            px, py = x + il - 1, y + jl - 1
            here = fd[x][y]
            if x > 0 and fd[x - 1][y] + dele[px] == here:
                out.append((nodes1[px], None))
                x -= 1
            elif y > 0 and fd[x][y - 1] + ins[py] == here:
                out.append((None, nodes2[py]))
                y -= 1
            elif l1[px] == il and l2[py] == jl:
                out.append((nodes1[px], nodes2[py]))
                x -= 1
                y -= 1
            else:
                aside.append((px, py))
                x, y = l1[px] - il, l2[py] - jl
    return out
