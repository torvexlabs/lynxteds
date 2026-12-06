"""The tree part of LynxTEDS: distances and lists written by hand, then against the `apted` and `zss` packages on random
trees (those two parts are skipped when the packages are not installed: pip install 'lynxteds[test]')."""
import random

import pytest

from lynxteds import tree_distance, tree_mapping
from lynxteds import zss as our_zss
from lynxteds.apted import APTED, Config, PerEditOperationConfig, meta_chained_config
from lynxteds.apted.helpers import Tree

T = Tree.from_text
LETTERS = "abcde"                                                   # few labels: many equally cheap edits, the hard case for the lists


def _nodes(root):
    out, stack = [], [root]
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(node.children)
    return out


def _random_tree(rng, size):
    nodes = [Tree(rng.choice(LETTERS))]
    for _ in range(size - 1):
        parent, child = rng.choice(nodes), Tree(rng.choice(LETTERS))
        parent.children.insert(rng.randint(0, len(parent.children)), child)
        nodes.append(child)
    return nodes[0]


@pytest.fixture(scope="module")
def pairs():
    rng = random.Random(20261206)
    return [(_random_tree(rng, rng.randint(1, 25)), _random_tree(rng, rng.randint(1, 25))) for _ in range(120)]


# ---- by hand ---------------------------------------------------------------------------------------------------------------------
def test_distances_written_by_hand():
    a = T("{f{d{a}{c{b}}}{e}}")
    assert tree_distance(a, T("{f{d{a}{c{b}}}{e}}")) == 0
    assert tree_distance(a, T("{f{d{a}{c{x}}}{e}}")) == 1           # one label changed
    assert tree_distance(a, T("{f{d{a}{c}}{e}}")) == 1              # one leaf removed
    assert tree_distance(a, T("{f{c{d{a}{b}}}{e}}")) == 2           # Zhang and Shasha's example: c moves above d
    assert tree_distance(T("{a}"), T("{b{c}{d}}")) == 3
    assert type(tree_distance(a, a)) is int


def test_own_costs_and_the_type_of_the_result():
    a, b = T("{a{b}{c}}"), T("{a{b}{x}}")
    assert tree_distance(a, b, rename_cost=lambda m, n: 0 if m.name == n.name else 3) == 2      # cheaper: delete c, insert x
    assert tree_distance(a, b, rename_cost=lambda m, n: 0 if m.name == n.name else 3, insert_cost=lambda n: 5) == 3
    half = tree_distance(a, b, rename_cost=lambda m, n: 0.0 if m.name == n.name else 0.5)
    assert half == 0.5 and type(half) is float
    per_node = lambda n: {"b": 2, "c": 7}.get(n.name, 1)
    assert tree_distance(a, T("{a}"), delete_cost=per_node) == 4    # a cost per node: delete a and b, rename c to a
    assert tree_distance(a, T("{a}"), delete_cost=per_node, rename_cost=lambda m, n: 0 if m.name == n.name else 100) == 9


def test_any_tree_type_through_children_and_label():
    a = {"tag": "ul", "kids": [{"tag": "li", "kids": []}, {"tag": "li", "kids": []}]}
    b = {"tag": "ul", "kids": [{"tag": "li", "kids": []}]}
    kids, tag = (lambda n: n["kids"]), (lambda n: n["tag"])
    assert tree_distance(a, b, children=kids, label=tag) == 1
    assert tree_distance(a, b, children=kids, label=lambda n: [n["tag"]]) == 1     # a label that cannot be hashed
    assert len(tree_mapping(a, b, children=kids, label=tag)) == 3


def test_a_very_deep_tree_needs_no_recursion():
    def chain(depth, last):
        root = node = Tree("x")
        for _ in range(depth - 2):
            child = Tree("x")
            node.children.append(child)
            node = child
        node.children.append(Tree(last))
        return root

    assert tree_distance(chain(2000, "x"), chain(2000, "y")) == 1   # Python's recursion limit is 1000


def test_the_list_written_by_hand():
    a, b = T("{a{b}{c}}"), T("{a{c}}")
    pairs_ = tree_mapping(a, b)
    assert [(m and m.name, n and n.name) for m, n in pairs_] == [("a", "a"), ("b", None), ("c", "c")]
    assert pairs_[0][0] is a and pairs_[0][1] is b                  # the caller's own node objects come back


def test_the_list_holds_every_node_once_and_costs_the_distance(pairs):
    rules = {
        "unit": {},
        "per node": {"delete_cost": lambda n: 1 + LETTERS.index(n.name), "insert_cost": lambda n: 2 + LETTERS.index(n.name) % 2,
                     "rename_cost": lambda m, n: abs(LETTERS.index(m.name) - LETTERS.index(n.name))},
    }
    for a, b in pairs:
        for costs in rules.values():
            listed = tree_mapping(a, b, **costs)
            left = [m for m, _ in listed if m is not None]
            right = [n for _, n in listed if n is not None]
            assert sorted(map(id, left)) == sorted(map(id, _nodes(a))) and sorted(map(id, right)) == sorted(map(id, _nodes(b)))
            delete = costs.get("delete_cost", lambda n: 1)
            insert = costs.get("insert_cost", lambda n: 1)
            rename = costs.get("rename_cost", lambda m, n: int(m.name != n.name))
            cost = sum(insert(n) if m is None else delete(m) if n is None else rename(m, n) for m, n in listed)
            assert cost == tree_distance(a, b, **costs)


# ---- the stand-ins by hand -------------------------------------------------------------------------------------------------------
def test_the_apted_stand_in_by_hand():
    a, b = T("{a{b}{c}}"), T("{a{b{d}}}")
    assert a.bracket() == "{a{b}{c}}" and repr(b) == "{a{b{d}}}"
    apted = APTED(a, b)
    assert apted.compute_edit_distance() == 2 and type(apted.compute_edit_distance()) is int
    assert apted.mapping_cost(apted.compute_edit_mapping()) == 2
    assert APTED(a, b, PerEditOperationConfig(0.4, 0.4, 0.6)).compute_edit_distance() == pytest.approx(0.8)
    chained = APTED(a, b, meta_chained_config(Config)())
    assert chained.compute_edit_distance().value == 2 and str(chained.compute_edit_distance()) == "2.0"
    assert chained.mapping_cost(chained.compute_edit_mapping()) == 2


def test_the_zss_stand_in_by_hand():
    N = our_zss.Node
    a = N("f").addkid(N("d").addkid(N("a")).addkid(N("c").addkid(N("b")))).addkid(N("e"))
    b = N("f").addkid(N("c").addkid(N("d").addkid(N("a")).addkid(N("b")))).addkid(N("e"))
    assert our_zss.simple_distance(a, b) == 2
    assert type(our_zss.simple_distance(a, b)).__name__ == "float64"
    cost, operations = our_zss.simple_distance(a, b, return_operations=True)
    assert cost == 2 and sum(op.type != our_zss.Operation.match for op in operations) == 2
    assert a.get("c").label == "c" and a.get("zz") is None and "b" in a and "zz" not in a
    assert [n.label for n in a.iter()] == ["f", "d", "e", "a", "c", "b"]


# ---- against the apted package ---------------------------------------------------------------------------------------------------
def _apted_rule(module, delete, insert, rename):
    class Rule(module.Config):
        def delete(self, node):
            return delete

        def insert(self, node):
            return insert

        def rename(self, node1, node2):
            return rename(node1.name, node2.name)

    return Rule()


APTED_RULES = {                                                     # one price per kind of edit: apted 1.0.3 is exact for these.
    "weights": (2, 3, lambda m, n: int(m != n)),                    # Where a price differs from node to node it can return more
    "dear rename": (1, 1, lambda m, n: 3 * int(m != n)),            # than the minimum, so those rules are tested against zss below.
    "fractions": (0.5, 0.75, lambda m, n: 0.25 * int(m != n)),
}


def test_the_distance_equals_apted(pairs):
    real = pytest.importorskip("apted", reason="pip install 'lynxteds[test]'")
    import lynxteds.apted as ours

    for a, b in pairs:
        theirs = real.APTED(a, b).compute_edit_distance()
        mine = ours.APTED(a, b).compute_edit_distance()
        assert mine == theirs == tree_distance(a, b) and type(mine) is type(theirs)
        for delete, insert, rename in APTED_RULES.values():
            theirs = real.APTED(a, b, _apted_rule(real, delete, insert, rename)).compute_edit_distance()
            mine = ours.APTED(a, b, _apted_rule(ours, delete, insert, rename)).compute_edit_distance()
            assert mine == pytest.approx(theirs, abs=1e-9) and type(mine) is type(theirs)
        theirs = real.APTED(a, b, real.PerEditOperationConfig(0.4, 0.4, 0.6)).compute_edit_distance()
        assert ours.APTED(a, b, ours.PerEditOperationConfig(0.4, 0.4, 0.6)).compute_edit_distance() == pytest.approx(theirs, abs=1e-9)
        theirs = real.APTED(a, b, real.meta_chained_config(real.Config)()).compute_edit_distance()
        assert ours.APTED(a, b, ours.meta_chained_config(ours.Config)()).compute_edit_distance().value == theirs.value


def test_the_list_equals_apted_pair_for_pair(pairs):
    real = pytest.importorskip("apted", reason="pip install 'lynxteds[test]'")
    import lynxteds.apted as ours

    def lists(module, a, b, config):
        apted = module.APTED(a, b, config)
        apted.compute_edit_distance()
        return apted.compute_edit_mapping()

    for a, b in pairs:
        for rule in [None] + list(APTED_RULES.values()):
            theirs = lists(real, a, b, rule and _apted_rule(real, *rule))
            mine = lists(ours, a, b, rule and _apted_rule(ours, *rule))
            assert len(mine) == len(theirs) and all(p[0] is q[0] and p[1] is q[1] for p, q in zip(mine, theirs))


# ---- against the zss package -----------------------------------------------------------------------------------------------------
ZSS_RULES = {                                                       # insert(node), remove(node), update(node, node)
    "unit": (lambda n: 1, lambda n: 1, lambda m, n: int(m.name != n.name)),
    "weights": (lambda n: 3, lambda n: 2, lambda m, n: int(m.name != n.name)),
    "per node": (lambda n: 2 + LETTERS.index(n.name) % 2, lambda n: 1 + LETTERS.index(n.name),
                 lambda m, n: abs(LETTERS.index(m.name) - LETTERS.index(n.name))),
    "fractions": (lambda n: 0.75, lambda n: 0.5, lambda m, n: 0.0 if m.name == n.name else 0.25 * (1 + LETTERS.index(m.name))),
}


def test_the_distance_and_the_operations_equal_zss(pairs):
    real = pytest.importorskip("zss", reason="pip install 'lynxteds[test]'")
    kids = lambda n: n.children

    for a, b in pairs[:60]:
        for name, (insert, remove, update) in ZSS_RULES.items():
            theirs, their_ops = real.distance(a, b, kids, insert, remove, update, return_operations=True)
            mine, my_ops = our_zss.distance(a, b, kids, insert, remove, update, return_operations=True)
            assert mine == pytest.approx(theirs, abs=1e-9) and type(mine) is type(theirs)
            assert our_zss.distance(a, b, kids, insert, remove, update) == mine
            assert len(my_ops) == len(their_ops)
            assert all(p.type == q.type and p.arg1 is q.arg1 and p.arg2 is q.arg2 for p, q in zip(my_ops, their_ops))
            assert tree_distance(a, b, insert_cost=insert, delete_cost=remove, rename_cost=update) == pytest.approx(theirs, abs=1e-9)


def test_simple_distance_equals_zss(pairs):
    real = pytest.importorskip("zss", reason="pip install 'lynxteds[test]'")

    def as_zss(node):                                               # the same tree as zss's own Node type
        out = real.Node(node.name)
        for child in node.children:
            out.addkid(as_zss(child))
        return out

    for a, b in pairs[:60]:
        za, zb = as_zss(a), as_zss(b)
        assert our_zss.simple_distance(za, zb) == real.simple_distance(za, zb)                     # the default label cost
        differ = lambda x, y: int(x != y)
        assert our_zss.simple_distance(za, zb, label_dist=differ) == real.simple_distance(za, zb, label_dist=differ) == tree_distance(a, b)
        near = (                                                    # one answer away from the unit costs: the price tables, not the fast lane
            lambda x, y: 0 if {x, y} <= {"a", "b"} else int(x != y),            # a and b alike
            lambda x, y: 2 if x == "" else int(x != y),                         # inserting costs 2
            lambda x, y: 0.0 if x == y else 1.0 - 0.5 * (x == "e"),             # e is cheaper to remove and to change
            lambda x, y: float(x != y),                                         # the unit costs as floats: the fast lane
        )
        for rule in near:
            assert our_zss.simple_distance(za, zb, label_dist=rule) == real.simple_distance(za, zb, label_dist=rule)
