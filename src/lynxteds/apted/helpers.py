"""The helpers of the `apted` package, for code that imports them: `Tree` and `ChainedValue`."""
from __future__ import annotations

__all__ = ["Tree", "ChainedValue"]


class Tree:
    """A tree node with a name and children. `Tree.from_text("{a{b}{c}}")` reads the bracket notation; `bracket()` writes it."""

    def __init__(self, name, *children):
        self.name = name
        self.children = list(children)

    def bracket(self) -> str:
        return "{" + str(self.name) + "".join(child.bracket() for child in self.children) + "}"

    def __repr__(self) -> str:
        return self.bracket()

    @classmethod
    def from_text(cls, text: str) -> "Tree":
        """the tree written in bracket notation: `{A{B{X}{Y}}{C}}` is A with children B (which has X and Y) and C"""
        open_names: list = []                                       # the names of the nodes still open, outermost first
        open_children: list = []                                    # their children read so far
        root = None
        for letter in text:
            if letter == "{":
                open_names.append("")
                open_children.append([])
            elif letter == "}":
                node = cls(open_names.pop(), *open_children.pop())
                if open_children:
                    open_children[-1].append(node)
                elif root is None:
                    root = node
            else:
                open_names[-1] += letter
        return root


class ChainedValue:
    """A number that prints and compares as its `value`. A chained config's distance is one of these (`.value` is the number);
    here the chain itself is not kept: the list of matched nodes comes from the distance tables."""

    def __init__(self, value=0, chain_=None):
        self.value = value
        self.chain = chain_ or []

    def __add__(self, other):
        return ChainedValue(self.value + getattr(other, "value", other))

    __radd__ = __add__

    def __sub__(self, other):
        return ChainedValue(self.value - getattr(other, "value", other))

    def __neg__(self):
        return ChainedValue(-self.value)

    def __bool__(self):
        return bool(self.value)

    def __repr__(self):
        return repr(self.value)

    def __str__(self):
        return str(self.value)

    def __hash__(self):
        return hash(self.value)

    def __lt__(self, other):
        return self.value < getattr(other, "value", other)

    def __eq__(self, other):
        return self.value == getattr(other, "value", other)

    def __int__(self):
        return self.value
