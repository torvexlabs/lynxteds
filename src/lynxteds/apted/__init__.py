"""A stand-in for the `apted` package: the same names and calls, computed by the LynxTEDS kernel.

    from lynxteds.apted import APTED, Config          # instead of: from apted import APTED, Config
    from lynxteds.apted.helpers import Tree

    APTED(tree1, tree2).compute_edit_distance()
    APTED(tree1, tree2, MyConfig()).compute_edit_mapping()     # [(node or None, node or None), ...]

Written from the behaviour of apted 1.0.3 (J. F. Pimentel's Python port of APTED), not from its code. The distance is the
exact tree edit distance; the plain mapping is the list apted's `Config.compute_edit_mapping` gives, pair for pair. Two
differences, both stated in the README: with a chained config the list is a cheapest valid one but not always the one apted
picks among equally cheap lists; and where delete or insert costs depend on the node, apted 1.0.3 can return more than the
minimum, while this returns the minimum.
"""
from __future__ import annotations

from ..trees import _Solved, _unit_distance, _walk
from .helpers import ChainedValue, Tree

__all__ = ["APTED", "Config", "PerEditOperationConfig", "meta_chained_config"]


def _name(node):
    return node.name


class Config:
    """The cost model: override `delete`, `insert`, `rename` and `children` in a subclass."""

    valuecls = int

    def delete(self, node):
        """the cost of deleting a node"""
        return 1

    def insert(self, node):
        """the cost of inserting a node"""
        return 1

    def rename(self, node1, node2):
        """the cost of turning node1 into node2"""
        return int(node1.name != node2.name)

    def children(self, node):
        """the children of a node, in order"""
        return getattr(node, "children", [])

    def compute_edit_mapping(self, apted):
        """the list of pairs (node of the first tree or None, node of the second or None) of a cheapest edit"""
        return _walk(apted._solve())

    def mapping_cost(self, mapping):
        """the summed cost of a mapping under this cost model"""
        cost = 0
        for node1, node2 in mapping:
            if node1 is None:
                cost += self.insert(node2)
            elif node2 is None:
                cost += self.delete(node1)
            else:
                cost += self.rename(node1, node2)
        return cost


class PerEditOperationConfig(Config):
    """One cost per kind of operation; a rename costs `ren_cost` when the names differ."""

    def __init__(self, del_cost, ins_cost, ren_cost):
        self.del_cost = del_cost
        self.ins_cost = ins_cost
        self.ren_cost = ren_cost

    def delete(self, node):
        return self.del_cost

    def insert(self, node):
        return self.ins_cost

    def rename(self, node1, node2):
        return int(node1.name != node2.name) * self.ren_cost


def meta_chained_config(config_cls):
    """A config class whose distance is a `ChainedValue` (read its number with `.value`) and whose `compute_edit_mapping`
    gives the list of matched nodes."""

    class ChainedConfig(config_cls):
        valuecls = ChainedValue
        _chained = True

        def compute_edit_mapping(self, apted):
            if apted.mapping is None:
                apted.mapping = _walk(apted._solve())
            return apted.mapping

        def mapping_cost(self, mapping):
            cost = 0
            for row, col in mapping:
                if row is None:
                    cost += config_cls.insert(self, col)
                elif col is None:
                    cost += config_cls.delete(self, row)
                else:
                    cost += config_cls.rename(self, row, col)
            return cost

    return ChainedConfig


class APTED:
    """The tree edit distance of two trees under a `Config`."""

    def __init__(self, tree1, tree2, config=None, spf=None):
        self.tree1, self.tree2 = tree1, tree2
        self.config = config or Config()
        self.spf = spf                                              # accepted for compatibility; there is one algorithm here
        self.result = None
        self.mapping = None
        self._solved = None

    def _solve(self) -> _Solved:
        if self._solved is None:
            c, kind = self.config, type(self.config)
            # a cost the config did not override is the default one, which the kernel knows without calling Python per node
            self._solved = _Solved(self.tree1, self.tree2, c.children, _name,
                                   None if kind.insert is Config.insert else c.insert,
                                   None if kind.delete is Config.delete else c.delete,
                                   None if kind.rename is Config.rename else c.rename)
        return self._solved

    def _default_costs(self) -> bool:
        kind = type(self.config)
        return kind.insert is Config.insert and kind.delete is Config.delete and kind.rename is Config.rename

    def compute_edit_distance(self):
        """the distance: an int when every cost is a whole number, else a float; a ChainedValue with a chained config"""
        if self.result is None:
            chained = getattr(self.config, "_chained", False)
            value = None
            if self._solved is None and not chained and self._default_costs():
                # apted's default costs: the integer kernel, no tables; they are built if the list is asked for
                value = _unit_distance(self.tree1, self.tree2, self.config.children, _name)
            if value is None:
                s = self._solve()
                value = int(round(s.value)) if s.whole else float(s.value)
            self.result = ChainedValue(float(value)) if chained else value
        return self.result

    def compute_edit_distance_spf_test(self, spf_type):
        """apted's test hook for its single-path functions; the distance does not depend on it here"""
        return self.compute_edit_distance()

    def compute_edit_mapping(self):
        """the list of pairs of a cheapest edit, as the config computes it"""
        return self.config.compute_edit_mapping(self)

    def mapping_cost(self, mapping):
        return self.config.mapping_cost(mapping)
