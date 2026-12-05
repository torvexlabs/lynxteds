"""LynxTEDS against the official code (tests/official_teds.py, IBM's PubTabNet src/metric.py) and against scores written by hand."""
import json
import random

import pytest

from lynxteds import TEDS, teds, teds_s
from lynxteds.cli import main

W = lambda body: f"<html><body><table>{body}</table></body></html>"
R = lambda n, text="x": "<tr>" + "".join(f"<td>{text}</td>" for _ in range(n)) + "</tr>"


# ---- by hand ---------------------------------------------------------------------------------------------------------------------
def test_structure_scores_written_by_hand():
    page = W(R(3) * 3)                                    # 1 table + 3 rows + 9 cells: 12 nodes under the table
    assert teds_s(page, page) == 1.0
    assert teds_s(W(R(3) + R(2) + R(3)), page) == pytest.approx(1 - 1 / 12, abs=1e-15)
    assert teds_s(page.replace("<td>x</td>", '<td colspan="2">x</td>', 1), page) == pytest.approx(1 - 1 / 12, abs=1e-15)
    assert teds_s(W(R(3) * 4), page) == pytest.approx(1 - 4 / 16, abs=1e-15)
    assert teds_s(page, "<html><body><p>a</p></body></html>") == 0.0
    assert teds_s("", page) == 0.0 and teds_s(page, "") == 0.0


def test_text_scores_written_by_hand():
    true = W("<tr><td>abcd</td><td>x</td></tr>")
    assert teds(true, true) == 1.0
    assert teds(W("<tr><td>abce</td><td>x</td></tr>"), true) == pytest.approx(1 - 0.25 / 3, abs=1e-15)   # one letter of four, 3 nodes
    assert teds(W("<tr><td></td><td>x</td></tr>"), true) == pytest.approx(1 - 1 / 3, abs=1e-15)          # an empty cell against text costs 1
    assert teds_s(W("<tr><td>abce</td><td>x</td></tr>"), true) == 1.0                                      # TEDS-S ignores the text


def test_two_empty_tables_score_one():
    empty = W("")
    assert teds_s(empty, empty) == 1.0 and teds(empty, empty) == 1.0      # the one difference: the official code divides by zero here
    assert teds_s(empty, W(R(1))) == 0.0 and teds_s(W(R(1)), empty) == 0.0   # one empty, one not: 0, as the official code


def test_the_compiled_kernel_is_loaded():
    import os

    from lynxteds import fast_teds

    if os.environ.get("LYNXTEDS_KERNEL") == "python":
        assert fast_teds.KERNEL == "python"
    else:
        assert fast_teds.KERNEL != "python", "this wheel carries no compiled kernel for the platform"


# ---- against the official code -------------------------------------------------------------------------------------------------
official = pytest.importorskip("official_teds", reason="the official code needs apted and distance: pip install 'lynxteds[test]'")
WORDS = ["12", "3.4", "Total", "(5)", "—", "net", "Ж", "表", "a b", ""]


def _cell(rng):
    text = rng.choice(WORDS)
    if rng.random() < 0.15:
        text = f"<b>{text}</b>{rng.choice(WORDS)}"
    span = ""
    if rng.random() < 0.15:
        span += f' colspan="{rng.choice([2, 3])}"'
    if rng.random() < 0.1:
        span += f' rowspan="{rng.choice([2, 3])}"'
    return f"<td{span}>{text}</td>"


def _table(rng):
    rows = ["<tr>" + "".join(_cell(rng) for _ in range(rng.randint(1, 5))) + "</tr>" for _ in range(rng.randint(1, 6))]
    if rng.random() < 0.4:
        k = rng.randint(1, len(rows))
        return W("<thead>" + "".join(rows[:k]) + "</thead><tbody>" + "".join(rows[k:]) + "</tbody>")
    return W("".join(rows))


def _changed(page, rng):
    for _ in range(rng.randint(0, 3)):
        r = rng.random()
        if r < 0.25 and "<td>" in page:
            page = page.replace("<td>", "<td colspan=\"2\">", 1)
        elif r < 0.5:
            i = page.find("</tr>")
            page = page[:i] + _cell(rng) + page[i:] if i > 0 else page
        elif r < 0.75 and page.count("<td") > 1:
            i = page.find("<td")
            page = page[:i] + page[page.find("</td>", i) + 5:]
        else:
            page = page.replace(rng.choice(WORDS[:8]), rng.choice(WORDS), 1)
    return page


@pytest.fixture(scope="module")
def pairs():
    rng = random.Random(20261202)
    out = []
    for _ in range(300):
        t = _table(rng)
        out.append((_changed(t, rng), t))
    return out


def test_teds_s_equals_the_official(pairs):
    off = official.TEDS(structure_only=True)
    assert [teds_s(p, t) for p, t in pairs] == [off.evaluate(p, t) for p, t in pairs]          # to the last bit


def test_teds_equals_the_official(pairs):
    off = official.TEDS(structure_only=False)
    for p, t in pairs:
        assert teds(p, t) == pytest.approx(off.evaluate(p, t), abs=1e-12)


def test_ignore_nodes_equals_the_official(pairs):
    for structure_only in (True, False):
        off = official.TEDS(structure_only=structure_only, ignore_nodes=["b", "thead", "tbody"])
        ours = TEDS(structure_only=structure_only, ignore_nodes=["b", "thead", "tbody"])
        for p, t in pairs[:100]:
            assert ours.evaluate(p, t) == pytest.approx(off.evaluate(p, t), abs=1e-12)


def test_batch_and_processes_give_the_same_scores(pairs):
    pred = {str(i): p for i, (p, _) in enumerate(pairs)}
    true = {str(i): {"html": t} for i, (_, t) in enumerate(pairs)}
    true["missing"] = {"html": pairs[0][1]}
    one = TEDS(structure_only=True).batch_evaluate(pred, true)
    assert one == TEDS(structure_only=True, n_jobs=2).batch_evaluate(pred, true)
    assert one["missing"] == 0.0 and len(one) == len(true)


def test_the_call_shape_gives_the_same_scores(pairs):
    for structure_only in (True, False):
        ours = TEDS(structure_only=structure_only)
        assert [ours(p, t) for p, t in pairs[:100]] == [ours.evaluate(p, t) for p, t in pairs[:100]]
    by_place = TEDS(True, ["b", "thead", "tbody"])                  # table_recognition_metric's order: (structure_only, ignore_nodes)
    by_name = TEDS(structure_only=True, ignore_nodes=["b", "thead", "tbody"])
    assert by_place.n_jobs == 1 and [by_place(p, t) for p, t in pairs[:100]] == [by_name.evaluate(p, t) for p, t in pairs[:100]]


def test_the_two_list_batch_gives_the_same_scores(pairs):
    preds, trues = [p for p, _ in pairs[:100]], [t for _, t in pairs[:100]]
    for structure_only in (True, False):
        one = TEDS(structure_only=structure_only)
        each = [one.evaluate(p, t) for p, t in zip(preds, trues)]
        assert one.batch_evaluate_html(preds, trues) == each                                   # PaddleOCR's batch call, this process
        assert TEDS(structure_only=structure_only, n_jobs=2).batch_evaluate_html(preds, trues) == each   # and two processes
    assert TEDS().batch_evaluate_html([], []) == []


def test_command_line(pairs, tmp_path, capsys):
    (tmp_path / "pred.json").write_text(json.dumps({str(i): p for i, (p, _) in enumerate(pairs[:20])}), encoding="utf-8")
    (tmp_path / "true.json").write_text(json.dumps({str(i): {"html": t} for i, (_, t) in enumerate(pairs[:20])}), encoding="utf-8")
    assert main([str(tmp_path / "pred.json"), str(tmp_path / "true.json"), "--structure", "--jobs", "1", "--out", str(tmp_path / "s.json")]) == 0
    assert capsys.readouterr().out.startswith("TEDS-S ")
    s = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert s == {str(i): teds_s(p, t) for i, (p, t) in enumerate(pairs[:20])}
