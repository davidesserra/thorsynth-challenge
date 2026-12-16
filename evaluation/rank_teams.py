#!/usr/bin/env python3
"""Aggregated ranking for ThorSynth leaderboards (Codabench spec).

Official ranking metrics per track:
  - mae      (lower better)
  - abs_me   (|ME|; lower better)
  - ssim     (higher better)

Teams are ranked on each metric; the final place is the mean of those ranks
(RankThenMean). Teams whose scores differ by less than the inter-reference
disagreement (``ref_disagreement`` from ``evaluate.py``, or ``--tie-eps``)
are treated as tied on that metric (average ranks).

PSNR, Pearson and ROI metrics are *not* used for ranking by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


RANKING_DEFAULT = ["mae", "abs_me", "ssim"]
HIGHER_IS_BETTER = {"ssim", "psnr", "pearson"}


def _is_higher_better(metric: str) -> bool:
    return metric in HIGHER_IS_BETTER


def _mean_value(agg_cell: Any) -> Optional[float]:
    if agg_cell is None:
        return None
    if isinstance(agg_cell, dict):
        m = agg_cell.get("mean")
        return float(m) if m is not None else None
    return float(agg_cell)


def _ranks_with_ties(
    pairs: List[Tuple[str, float]],
    *,
    higher_better: bool,
    tie_eps: float,
) -> Dict[str, float]:
    """Competition ranking with epsilon-ties → average rank."""
    ordered = sorted(pairs, key=lambda x: x[1], reverse=higher_better)
    ranks: Dict[str, float] = {}
    i = 0
    n = len(ordered)
    while i < n:
        j = i + 1
        while j < n and abs(ordered[j][1] - ordered[i][1]) <= tie_eps:
            j += 1
        # average rank of positions i..j-1 (1-based)
        avg = sum(range(i + 1, j + 1)) / (j - i)
        for k in range(i, j):
            ranks[ordered[k][0]] = float(avg)
        i = j
    return ranks


def rank_then_mean(
    submissions: List[Dict[str, Any]],
    metrics: List[str],
    tie_eps: Dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    tie_eps = tie_eps or {}
    values: Dict[str, Dict[str, float]] = {}
    for sub in submissions:
        team = sub["team"]
        agg = sub["aggregates"]
        values[team] = {}
        for m in metrics:
            mean = _mean_value(agg.get(m))
            if mean is None:
                continue
            values[team][m] = mean

    ranks: Dict[str, Dict[str, float]] = {t: {} for t in values}
    for m in metrics:
        present = [(t, values[t][m]) for t in values if m in values[t]]
        if not present:
            continue
        eps = float(tie_eps.get(m, 0.0))
        # map abs_me tie key from ref_disagree_abs_me etc.
        per_m = _ranks_with_ties(
            present,
            higher_better=_is_higher_better(m),
            tie_eps=eps,
        )
        for team, r in per_m.items():
            ranks[team][m] = r

    rows = []
    for team, per_m in ranks.items():
        if not per_m:
            continue
        avg = sum(per_m.values()) / len(per_m)
        rows.append(
            {
                "team": team,
                "rank_mean": avg,
                "ranks": per_m,
                "means": values[team],
            }
        )
    rows.sort(key=lambda r: r["rank_mean"])
    # places with ties on rank_mean
    place = 1
    i = 0
    while i < len(rows):
        j = i + 1
        while j < len(rows) and abs(rows[j]["rank_mean"] - rows[i]["rank_mean"]) < 1e-12:
            j += 1
        for k in range(i, j):
            rows[k]["place"] = place
        place += j - i
        i = j
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="JSON list of team aggregates")
    ap.add_argument("--out", type=Path, default=Path("ranking.json"))
    ap.add_argument(
        "--metrics",
        nargs="*",
        default=None,
        help=f"Metric keys to rank (default: {RANKING_DEFAULT})",
    )
    ap.add_argument(
        "--tie-eps-mae",
        type=float,
        default=None,
        help="Tie threshold for mae (default: from ref_disagreement if present)",
    )
    ap.add_argument("--tie-eps-abs-me", type=float, default=None)
    ap.add_argument("--tie-eps-ssim", type=float, default=None)
    args = ap.parse_args()

    raw = json.loads(args.input.read_text())
    # Allow either a bare list or {"submissions": [...], "ref_disagreement": {...}}
    if isinstance(raw, dict):
        submissions = raw.get("submissions", raw.get("teams", []))
        ref_dis = raw.get("ref_disagreement", {})
    else:
        submissions = raw
        ref_dis = {}

    metrics = list(args.metrics) if args.metrics else list(RANKING_DEFAULT)

    tie_eps = {
        "mae": args.tie_eps_mae
        if args.tie_eps_mae is not None
        else float(ref_dis.get("ref_disagree_mae") or 0.0),
        "abs_me": args.tie_eps_abs_me
        if args.tie_eps_abs_me is not None
        else float(ref_dis.get("ref_disagree_abs_me") or 0.0),
        "ssim": args.tie_eps_ssim
        if args.tie_eps_ssim is not None
        else float(ref_dis.get("ref_disagree_ssim") or 0.0),
    }

    ranking = rank_then_mean(submissions, metrics, tie_eps=tie_eps)
    args.out.write_text(
        json.dumps(
            {"metrics": metrics, "tie_eps": tie_eps, "ranking": ranking},
            indent=2,
        )
    )
    print(f"Wrote {args.out}")
    for row in ranking:
        print(f"{row['place']:3d}  {row['team']:30s}  rank_mean={row['rank_mean']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
