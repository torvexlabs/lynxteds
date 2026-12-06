"""LynxTEDS: a compiled, exact tree edit distance. General trees, stand-ins for `apted` and `zss`, and TEDS / TEDS-S with
the scores of the official code.

    from lynxteds import tree_distance, tree_mapping
    tree_distance(a, b)                 # any two ordered, labelled trees; own costs as keyword arguments
    tree_mapping(a, b)                  # which node became which

    from lynxteds.apted import APTED, Config        # instead of: from apted import APTED, Config
    from lynxteds import zss                        # instead of: import zss

    from lynxteds import teds, teds_s
    teds(pred_html, true_html)          # structure and cell text, 0..1
    teds_s(pred_html, true_html)        # structure only (TEDS-S)

    from lynxteds import TEDS           # the official class's interface (PubTabNet, src/metric.py)
    TEDS(structure_only=True).evaluate(pred_html, true_html)
    TEDS(n_jobs=8).batch_evaluate(pred_json, true_json)
    TEDS(n_jobs=8).batch_evaluate_html(pred_htmls, true_htmls)      # two lists, pair by pair (PaddleOCR's copy of the class)
    TEDS(structure_only=True)(pred_html, true_html)     # the call shape of the table_recognition_metric library
"""
from __future__ import annotations

from typing import Mapping, Sequence

from .fast_teds import score_s, score_w
from .trees import tree_distance, tree_mapping

__all__ = ["TEDS", "teds", "teds_s", "tree_distance", "tree_mapping"]
__version__ = "0.3.0"


def teds(pred: str, true: str, ignore_nodes: Sequence[str] | None = None) -> float:
    """TEDS of two HTML pages, structure and cell text (0..1), as the official TEDS(structure_only=False).evaluate."""
    return score_w(pred, true, ignore_nodes)


def teds_s(pred: str, true: str, ignore_nodes: Sequence[str] | None = None) -> float:
    """TEDS-S of two HTML pages, structure and spans only (0..1), as the official TEDS(structure_only=True).evaluate."""
    return score_s(pred, true, ignore_nodes)


def _one(job) -> float:
    pred, true, structure_only, ignore_nodes = job
    return (score_s if structure_only else score_w)(pred, true, ignore_nodes)


class TEDS:
    """The official class's interface.

    structure_only  True = TEDS-S (structure and spans), False = TEDS (with cell text)
    n_jobs          processes for batch_evaluate and batch_evaluate_html (1 = this process); on Windows and macOS call it under `if __name__ == "__main__":`
    ignore_nodes    tags removed before scoring (their content kept), as the official option
    """

    def __init__(self, structure_only: bool = False, n_jobs: int = 1, ignore_nodes: Sequence[str] | None = None):
        if not isinstance(n_jobs, int) and ignore_nodes is None:   # table_recognition_metric's order: TEDS(structure_only, ignore_nodes)
            n_jobs, ignore_nodes = 1, n_jobs
        if n_jobs < 1:
            raise ValueError("n_jobs is 1 or more")
        self.structure_only, self.n_jobs, self.ignore_nodes = structure_only, n_jobs, ignore_nodes

    def evaluate(self, pred: str, true: str) -> float:
        """One predicted page against its key: the score, 0..1."""
        return _one((pred, true, self.structure_only, self.ignore_nodes))

    def __call__(self, pred: str, gt: str) -> float:
        """The same as evaluate: the call shape of the table_recognition_metric library, TEDS(...)(pred, gt)."""
        return _one((pred, gt, self.structure_only, self.ignore_nodes))

    def batch_evaluate(self, pred_json: Mapping[str, str], true_json: Mapping[str, Mapping[str, str]]) -> dict[str, float]:
        """{name: predicted HTML} against {name: {"html": key HTML}} -> {name: score}, for every name of the key (a missing prediction scores 0)."""
        names = list(true_json)
        jobs = [(pred_json.get(k, ""), true_json[k]["html"], self.structure_only, self.ignore_nodes) for k in names]
        return dict(zip(names, self._many(jobs)))

    def batch_evaluate_html(self, pred_htmls: Sequence[str], true_htmls: Sequence[str]) -> list[float]:
        """Two lists of HTML, pair by pair -> the list of scores (the batch call of PaddleOCR's copy of the class)."""
        return self._many([(p, t, self.structure_only, self.ignore_nodes) for p, t in zip(pred_htmls, true_htmls)])

    def _many(self, jobs) -> list[float]:
        if self.n_jobs == 1 or len(jobs) < 2:
            return [_one(j) for j in jobs]
        import multiprocessing as mp

        with mp.Pool(self.n_jobs) as pool:
            return pool.map(_one, jobs, chunksize=max(1, min(64, len(jobs) // (4 * self.n_jobs))))
