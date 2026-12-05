"""lynxteds PRED.json TRUE.json: scores predicted tables against their key, in the official file format, and prints the mean."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import TEDS, __version__


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lynxteds", description="TEDS and TEDS-S of predicted HTML tables against their key (the official scores, compiled).")
    ap.add_argument("pred", help='a JSON file {"name": "<html>...</html>"}')
    ap.add_argument("true", help='a JSON file {"name": {"html": "<html>...</html>"}}, the official key format')
    ap.add_argument("--structure", action="store_true", help="TEDS-S: structure and spans only")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="processes (default: all cores)")
    ap.add_argument("--out", help="a JSON file for every table's score")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    pred = json.loads(Path(a.pred).read_text(encoding="utf-8"))
    true = json.loads(Path(a.true).read_text(encoding="utf-8"))
    scores = TEDS(structure_only=a.structure, n_jobs=max(1, a.jobs)).batch_evaluate(pred, true)
    if a.out:
        Path(a.out).write_text(json.dumps(scores), encoding="utf-8")
    name = "TEDS-S" if a.structure else "TEDS"
    mean = 100.0 * sum(scores.values()) / max(1, len(scores))
    print(f"{name} {mean:.2f} on {len(scores)} tables ({sum(k in pred for k in true)} predicted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
