"""Max / mean absolute difference between two bench_detector raw-output dumps (logits + boxes),
and the share of images whose top-scoring query and its class agree.

    python scripts/compare_dumps.py <dump dir A> <dump dir B> --queries 300 --classes 3 --out F.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--queries", type=int, default=300)
    p.add_argument("--classes", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    q, c = a.queries, a.classes
    dl, db, same_top, n = [], [], 0, 0
    for fa in sorted(Path(a.a).glob("*.bin")):
        if fa.name.startswith("input_"):
            continue
        x = np.fromfile(fa, np.float32)
        y = np.fromfile(Path(a.b) / fa.name, np.float32)
        lx, bx = x[: q * c].reshape(q, c), x[q * c:].reshape(q, 4)
        ly, by = y[: q * c].reshape(q, c), y[q * c:].reshape(q, 4)
        dl.append(np.abs(lx - ly).max())
        db.append(np.abs(bx - by).max())
        same_top += int(np.unravel_index(lx.argmax(), lx.shape) == np.unravel_index(ly.argmax(), ly.shape))
        n += 1
    res = {"a": a.a, "b": a.b, "images": n, "max_abs_logit_diff": float(max(dl)),
           "mean_max_abs_logit_diff": float(np.mean(dl)), "max_abs_box_diff": float(max(db)),
           "top_query_agreement": same_top / n}
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
