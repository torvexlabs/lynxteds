"""A stand-in for the `zss` package (Zhang-Shasha): the same names and calls, computed by the LynxTEDS kernel.

    from lynxteds import zss                          # instead of: import zss
    zss.simple_distance(A, B)
    zss.distance(A, B, get_children, insert_cost, remove_cost, update_cost, return_operations=True)

Written from the behaviour of zss 1.2.0 (T. Henderson and S. Johnson), not from its code. The distance is returned as a
numpy float64, as zss does. With `return_operations=True` the list is the one zss gives, operation for operation; like zss's,
it keeps only the last operation of a run of removals (or insertions) at the very start of a forest, so it can be shorter than
the whole edit. For a complete list, use `lynxteds.tree_mapping`.
"""
from __future__ import annotations

import numpy as np

from . import fast_teds
from .trees import _forest, _postorder, _Solved

__all__ = ["Node", "Operation", "distance", "simple_distance"]

try:                                                              # zss's own choice of the default label cost, in its order
    from editdist import distance as strdist
except ImportError:
    try:
        from editdistance import eval as strdist
    except ImportError:
        def strdist(a, b):
            """0 when the labels are equal, else 1 (used when no string edit distance library is installed)"""
            return 0 if a == b else 1


class Node:
    """A tree node with a label and children, the node type zss ships."""

    def __init__(self, label, children=None):
        self.label = label
        self.children = children or list()

    @staticmethod
    def get_children(node):
        return node.children

    @staticmethod
    def get_label(node):
        return node.label

    def addkid(self, node, before=False):
        """add a child (at the front when `before`); returns this node, so calls can be chained"""
        if before:
            self.children.insert(0, node)
        else:
            self.children.append(node)
        return self

    def _depth_first(self):
        stack = [self]
        while stack:
            node = stack.pop()
            yield node
            stack.extend(reversed(node.children))

    def get(self, label):
        """the first node with this label, this node first and then its subtrees left to right; None when there is none"""
        for node in self._depth_first():
            if node.label == label:
                return node
        return None

    def iter(self):
        """every node, level by level"""
        level = [self]
        while level:
            below = []
            for node in level:
                yield node
                below.extend(node.children)
            level = below

    def __contains__(self, b):
        """`label in tree` or `node in tree`: is there a node with that label (a node is looked up by its label)"""
        wanted = b if isinstance(b, str) else b.label
        return any(node.label == wanted for node in self._depth_first())

    def __eq__(self, b):
        """two nodes are equal when their labels are; comparing with something that is not a Node is an error"""
        if b is None:
            return False
        if not isinstance(b, Node):
            raise TypeError("Must compare against type Node")
        return self.label == b.label

    def __ne__(self, b):
        return not self == b

    def __repr__(self):
        return object.__repr__(self)[:-1] + " " + str(self.label) + ">"

    def __str__(self):
        lines = []
        for node in self._depth_first():
            lines.append(str(len(node.children)) + ":" + str(node.label))
        return "\n".join(lines)


class Operation:
    """One edit operation: `type` is remove, insert, update or match; `arg1` is the node of the first tree, `arg2` of the second."""

    remove = 0
    insert = 1
    update = 2
    match = 3

    def __init__(self, op, arg1=None, arg2=None):
        self.type = op
        self.arg1 = arg1
        self.arg2 = arg2

    def __repr__(self):
        return ("<Operation Remove>", "<Operation Insert>", "<Operation Update>", "<Operation Match>")[min(self.type, 3)]

    def __eq__(self, other):
        if other is None:
            return False
        if not isinstance(other, Operation):
            raise TypeError("Must compare against type Operation")
        return self.type == other.type and self.arg1 == other.arg1 and self.arg2 == other.arg2


REMOVE = Operation.remove
INSERT = Operation.insert
UPDATE = Operation.update
MATCH = Operation.match


def _operations(s: _Solved) -> list:
    """zss's list of operations: forward order, a matched pair of subtrees' operations before the operation on what follows
    them, and (as zss) only the last operation of a run of removals or insertions at the start of a forest"""
    nodes1, nodes2 = s.nodes1, s.nodes2
    l1, l2, dele, ins = s.l1.tolist(), s.l2.tolist(), s.dele.tolist(), s.ins.tolist()
    ren, td = s.ren, s.td
    out = []
    todo = [(len(nodes1) - 1, len(nodes2) - 1)]                   # a pair of subtrees to list, or an Operation ready to emit
    while todo:
        item = todo.pop()
        if isinstance(item, Operation):
            out.append(item)
            continue
        i, j = item
        il, jl = l1[i], l2[j]
        fd = _forest(s, i, j)
        x, y = i - il + 1, j - jl + 1
        back = []                                                   # this pair's items, last first
        while x > 0 or y > 0:
            if y == 0:                                              # zss keeps one removal for the whole run
                back.append(Operation(REMOVE, nodes1[x + il - 1]))
                break
            if x == 0:
                back.append(Operation(INSERT, arg2=nodes2[y + jl - 1]))
                break
            px, py = x + il - 1, y + jl - 1
            here = fd[x][y]
            if fd[x - 1][y] + dele[px] == here:                     # the first of the three that gives the minimum, in zss's order
                back.append(Operation(REMOVE, nodes1[px]))
                x -= 1
            elif fd[x][y - 1] + ins[py] == here:
                back.append(Operation(INSERT, arg2=nodes2[py]))
                y -= 1
            elif l1[px] == il and l2[py] == jl:
                back.append(Operation(MATCH if here == fd[x - 1][y - 1] else UPDATE, nodes1[px], nodes2[py]))
                x -= 1
                y -= 1
            else:
                back.append((px, py))
                x, y = l1[px] - il, l2[py] - jl
        todo.extend(back)                                           # popped from the end: the first operation comes out first
    return out


def distance(A, B, get_children, insert_cost, remove_cost, update_cost, return_operations=False):
    """The tree edit distance from tree A to tree B with the caller's cost functions.

    get_children(node) -> the node's children; insert_cost(node of B), remove_cost(node of A), update_cost(node of A, node of B).
    With return_operations=True: (distance, list of Operation).
    """
    s = _Solved(A, B, get_children, None, insert_cost, remove_cost, update_cost)
    value = np.float64(s.value)
    return (value, _operations(s)) if return_operations else value


def _plain(remove, insert, update, u1, u2) -> bool:
    """True when the caller's answers are exactly the unit costs: 1 to remove, 1 to insert, 0 to update a label to itself
    and 1 to update it to any other label"""
    same = np.asarray(u1)[:, None] == np.asarray(u2)[None, :]
    return bool((remove == 1).all() and (insert == 1).all() and (update == np.where(same, 0.0, 1.0)).all())


def _by_labels(A, B, get_children, get_label, label_dist, return_operations):
    """simple_distance with label_dist asked once per distinct label and once per distinct pair of labels (its costs depend
    on the labels only) -> (distance, the solved tables or None); None when a label cannot be hashed. When every answer is
    the unit cost and no list is wanted, the integer kernel gives the distance: the answers were checked, not guessed."""
    read1, read2 = _postorder(A, get_children), _postorder(B, get_children)
    keys: dict = {}
    try:                                                          # a label is its type and value, so 1 and True stay two labels
        ids1 = [keys.setdefault((type(x), x), len(keys)) for x in map(get_label, read1[0])]
        ids2 = [keys.setdefault((type(x), x), len(keys)) for x in map(get_label, read2[0])]
    except TypeError:
        return None
    labels = [None] * len(keys)
    for (_, x), k in keys.items():
        labels[k] = x
    u1, u2 = sorted(set(ids1)), sorted(set(ids2))
    at1, at2 = {k: i for i, k in enumerate(u1)}, {k: j for j, k in enumerate(u2)}
    remove = [label_dist(labels[k], "") for k in u1]
    insert = [label_dist("", labels[k]) for k in u2]
    update = [[label_dist(labels[k], labels[m]) for m in u2] for k in u1]
    costs = np.asarray(remove, np.float64), np.asarray(insert, np.float64), np.asarray(update, np.float64)
    if not return_operations and _plain(*costs, u1, u2):
        ids = np.asarray(ids1, np.int64), np.asarray(ids2, np.int64)
        return fast_teds.distance_s(ids[0], read1[1], read1[2], ids[1], read2[1], read2[2]), None
    whole = all(isinstance(v, int) for v in remove + insert) and all(isinstance(v, int) for row in update for v in row)
    p1 = np.asarray([at1[k] for k in ids1], np.intp)
    p2 = np.asarray([at2[k] for k in ids2], np.intp)
    s = _Solved.from_tables(read1, read2, costs[0][p1], costs[1][p2], costs[2][p1[:, None], p2[None, :]], whole)
    return s.value, s


def simple_distance(A, B, get_children=Node.get_children, get_label=Node.get_label, label_dist=strdist, return_operations=False):
    """The tree edit distance when every cost comes from one function of two labels: inserting a node costs
    label_dist('', label), removing it label_dist(label, ''), updating label_dist(label of A's node, label of B's node)."""
    got = _by_labels(A, B, get_children, get_label, label_dist, return_operations)
    if got is not None:
        value, s = np.float64(got[0]), got[1]
        return (value, _operations(s)) if return_operations else value
    return distance(
        A, B, get_children,
        insert_cost=lambda node: label_dist("", get_label(node)),
        remove_cost=lambda node: label_dist(get_label(node), ""),
        update_cost=lambda a, b: label_dist(get_label(a), get_label(b)),
        return_operations=return_operations,
    )
