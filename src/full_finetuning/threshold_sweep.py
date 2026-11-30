"""
Global logit-threshold sweep for ExSL (no oracle, one threshold for all questions).

Step 1 (GPU, once):
    python -m src.full_finetuning.evaluate_full --dump_logits logits.json
Step 2 (CPU, instant):
    python -m src.full_finetuning.threshold_sweep logits.json

Protocol
--------
* Curve: micro P / R / F6 for every threshold in the grid, per dataset, with and
  without bridge-table completion.
* Spider Dev has no separate tuning split, so the Dev number for a tuned
  threshold is estimated with grouped k-fold CV over db_id (threshold picked
  on the other folds, evaluated on the held-out fold, counts pooled).
* Spider-Ent is a clean transfer number: threshold picked on Spider Dev,
  applied unchanged to Spider-Ent.
"""

import argparse
import json
import random
from collections import defaultdict

import numpy as np

from src.data_loaders.spider_data import get_spider_schema_ddl_and_candidates
from src.data_loaders.spider_ent_data import schema_with_parsed_candidates as ent_candidates
from src.utils import add_missing_bridge_tables

BETA_SQ = 36


def f6(tp, pred, gold):
    p = tp / pred if pred else 0.0
    r = tp / gold if gold else 0.0
    d = BETA_SQ * p + r
    return p, r, ((1 + BETA_SQ) * p * r / d if d else 0.0)


def item_counts(scores, gold, thr, db_tables, bridge):
    pred = {}
    for t, c, logit in scores:
        if logit >= thr:
            pred.setdefault(t, []).append(c)
    if bridge:
        pred = add_missing_bridge_tables(pred, db_tables)
    pc = {(t.lower(), c.lower()) for t, cols in pred.items() for c in cols if t and c}
    gc = {(t.lower(), c.lower()) for t, cols in gold.items() for c in (cols or []) if t and c}
    return len(pc & gc), len(pc), len(gc)


def build_counts(items, thresholds, tables_for, bridge):
    """-> array [n_items, n_thresholds, 3] of (tp, pred, gold)."""
    out = np.zeros((len(items), len(thresholds), 3), dtype=np.int64)
    for i, it in enumerate(items):
        tabs = tables_for(it["key"])
        for j, thr in enumerate(thresholds):
            out[i, j] = item_counts(it["scores"], it["gold"], thr, tabs, bridge)
    return out


def metrics_at(counts, j):
    tp, pred, gold = counts[:, j].sum(axis=0)
    return f6(tp, pred, gold)


def best_j(counts):
    return max(range(counts.shape[1]), key=lambda j: metrics_at(counts, j)[2])


def grouped_cv(counts, keys, k, seed=0):
    groups = sorted(set(keys))
    random.Random(seed).shuffle(groups)
    fold_of = {g: i % k for i, g in enumerate(groups)}
    fold = np.array([fold_of[x] for x in keys])
    pooled = np.zeros(3, dtype=np.int64)
    chosen = []
    for f in range(k):
        j = best_j(counts[fold != f])
        chosen.append(j)
        pooled += counts[fold == f][:, j].sum(axis=0)
    return f6(*pooled), chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logits")
    ap.add_argument("--min", type=float, default=-8.0)
    ap.add_argument("--max", type=float, default=0.0)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--baseline", type=float, default=-3.0)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    with open(a.logits, encoding="utf-8") as f:
        data = json.load(f)

    grid = list(np.round(np.arange(a.min, a.max + 1e-9, a.step), 4))
    if a.baseline not in grid:
        grid = sorted(grid + [a.baseline])
    jb = grid.index(a.baseline)

    spider_tabs = get_spider_schema_ddl_and_candidates() if "spider" in data else None
    sources = {
        "spider": (lambda k: spider_tabs[k]) if spider_tabs else None,
        "spider_ent": lambda k: ent_candidates[k],
    }

    for bridge in (False, True):
        print(f"\n{'#' * 60}\n#  {'Mit' if bridge else 'Ohne'} Bridge-Tables\n{'#' * 60}")
        counts = {n: build_counts(data[n], grid, sources[n], bridge) for n in data}

        for n, c in counts.items():
            print(f"\n{n}:  thr |   P      R      F6")
            for j, thr in enumerate(grid):
                p, r, s = metrics_at(c, j)
                mark = "  <- baseline" if j == jb else ""
                print(f"     {thr:6.2f} | {p:.4f} {r:.4f} {s:.4f}{mark}")

        if "spider" in counts:
            c = counts["spider"]
            j = best_j(c)
            keys = [it["key"] for it in data["spider"]]
            (cp, cr, cs), chosen = grouped_cv(c, keys, a.folds)
            print(f"\nSpider Dev: bester Threshold (in-sample) = {grid[j]}  F6={metrics_at(c, j)[2]:.4f}")
            print(f"Spider Dev: baseline {a.baseline}            F6={metrics_at(c, jb)[2]:.4f}")
            print(f"Spider Dev: {a.folds}-fold CV (gruppiert nach db_id) F6={cs:.4f} "
                  f"(P={cp:.4f}, R={cr:.4f}); gewählte Thresholds: {[grid[x] for x in chosen]}")
            if "spider_ent" in counts:
                e = counts["spider_ent"]
                p, r, s = metrics_at(e, j)
                print(f"Spider-Ent @ {grid[j]} (auf Dev gewählt): F6={s:.4f} (P={p:.4f}, R={r:.4f})")
                print(f"Spider-Ent @ baseline {a.baseline}:       F6={metrics_at(e, jb)[2]:.4f}")


if __name__ == "__main__":
    main()
