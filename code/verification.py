#!/usr/bin/env python3
"""
verification.py — Functional verification for real SCA experiments (not a unit test).

This module implements *sanity/validation checks* that are standard in SCA projects to
ensure the measured leakage and key recovery are not artifacts of:
- wrong labels / mis-parsing of .npz
- broken fixed/random split
- preprocessing destroying information
- POI overfitting
- CPA accidentally using truth / bias
- accidental correlations (false positives)

It is intended to run on YOUR real dataset and produce:
- verification_report.json
- verification_summary.csv
- a small set of "control" plots (optional, if visualizer is available)

How to use:
  from verification import run_verification
  report = run_verification(...)
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from typing import Callable, Iterable, Dict, Any, List, Optional, Tuple

# Optional plotting
try:
    from visualizer import plot_tvla, plot_nicv
    _HAS_VIZ = True
except Exception:
    _HAS_VIZ = False

# Pipeline functions
from tvla import compute_tvla_streaming
from nicv import compute_nicv_streaming
from cpa import run_cpa_blocks


@dataclass
class VerifyConfig:
    tvla_threshold: float = 4.5
    # Controls
    n_control_traces: int = 5000          # how many traces to use for control checks
    nicv_subset_size: int = 5000          # for POI stability checks
    nicv_repeats: int = 3                 # disjoint subsets
    poi_k: int = 50
    poi_overlap_min: float = 0.50         # overlap fraction between subsets
    # CPA sanity checks
    cpa_traces: int = 20000               # traces used for CPA sanity checks
    cpa_blocks: Tuple[Tuple[int,int], ...] = ((0, 32),)  # default first tile for speed
    k_offset: int = 3
    cpa_min_acc: float = 0.30             # sanity floor (real data may be lower than synthetic)
    # Wrong-label / negative controls
    do_wrong_label_check: bool = True
    do_random_vs_random_tvla: bool = True
    do_random_poi_cpa: bool = True
    seed: int = 123


def _load_npz_min(load_trace_fn: Callable, p: Path):
    """Returns (wave, f, g, y) as 1D arrays using project's loader."""
    x, f, g, y = load_trace_fn(p)
    # Ensure 1D
    x = x[0] if getattr(x, "ndim", 1) == 2 else x
    f = f[0] if getattr(f, "ndim", 1) == 2 else f
    g = g[0] if getattr(g, "ndim", 1) == 2 else g
    y = y[0] if getattr(y, "ndim", 1) == 2 else y
    return x, f, g, y


def _iter_traces(files: List[Path], load_trace_fn: Callable, preprocess_fn: Optional[Callable], S: int):
    for p in files:
        x, _, _, _ = _load_npz_min(load_trace_fn, p)
        if preprocess_fn is not None:
            x = preprocess_fn(x)
        # guard length
        if len(x) != S:
            raise ValueError(f"Trace length mismatch: expected S={S}, got {len(x)} at {p}")
        yield x


def _iter_z_from_f(files: List[Path], load_trace_fn: Callable, coeff_index: int = 0):
    for p in files:
        _, f, _, _ = _load_npz_min(load_trace_fn, p)
        yield int(f[coeff_index])


def _basic_dataset_checks(files: List[Path], load_trace_fn: Callable) -> Dict[str, Any]:
    # Spot-check a few items for shape & key presence
    sample_paths = files[:min(10, len(files))]
    lengths = []
    f_shapes, g_shapes = [], []
    for p in sample_paths:
        x, f, g, y = _load_npz_min(load_trace_fn, p)
        lengths.append(len(x))
        f_shapes.append(tuple(f.shape))
        g_shapes.append(tuple(g.shape))
        # sanity: values in f for ternary datasets
    return {
        "checked_files": len(sample_paths),
        "trace_lengths": lengths,
        "trace_length_unique": sorted(set(lengths)),
        "f_shapes": f_shapes,
        "g_shapes": g_shapes,
    }


def _tvla_control_random_vs_random(
    rand_files: List[Path],
    load_trace_fn: Callable,
    preprocess_fn: Optional[Callable],
    S: int,
    cfg: VerifyConfig,
) -> Dict[str, Any]:
    """
    Negative control: split random traces into two random halves; TVLA should be ~0 (few exceed threshold).
    """
    rng = np.random.default_rng(cfg.seed)
    n = min(cfg.n_control_traces, len(rand_files))
    idx = rng.permutation(len(rand_files))[:n]
    half = n // 2
    a = [rand_files[i] for i in idx[:half]]
    b = [rand_files[i] for i in idx[half:2*half]]
    t, _, _ = compute_tvla_streaming(
        _iter_traces(a, load_trace_fn, preprocess_fn, S),
        _iter_traces(b, load_trace_fn, preprocess_fn, S),
        S
    )
    exceed = int(np.sum(np.abs(t) >= cfg.tvla_threshold))
    return {
        "n_a": len(a),
        "n_b": len(b),
        "exceed_points": exceed,
        "max_abs_t": float(np.max(np.abs(t))),
    }, t


def _tvla_positive_fixed_vs_random(
    fixed_files: List[Path],
    rand_files: List[Path],
    load_trace_fn: Callable,
    preprocess_fn: Optional[Callable],
    S: int,
    cfg: VerifyConfig,
) -> Dict[str, Any]:
    n = min(cfg.n_control_traces, len(fixed_files), len(rand_files))
    t, _, _ = compute_tvla_streaming(
        _iter_traces(fixed_files[:n], load_trace_fn, preprocess_fn, S),
        _iter_traces(rand_files[:n], load_trace_fn, preprocess_fn, S),
        S
    )
    exceed = int(np.sum(np.abs(t) >= cfg.tvla_threshold))
    return {
        "n_fixed": n,
        "n_rand": n,
        "exceed_points": exceed,
        "max_abs_t": float(np.max(np.abs(t))),
        "first_exceed": int(np.argmax(np.abs(t) >= cfg.tvla_threshold)) if exceed else None,
    }, t


def _nicv_poi_stability(
    rand_files: List[Path],
    load_trace_fn: Callable,
    preprocess_fn: Optional[Callable],
    S: int,
    cfg: VerifyConfig,
) -> Dict[str, Any]:
    """
    Recompute NICV on disjoint subsets and check POI overlap (guards POI overfitting / instability).
    """
    rng = np.random.default_rng(cfg.seed)
    n = min(cfg.nicv_subset_size * cfg.nicv_repeats, len(rand_files))
    idx = rng.permutation(len(rand_files))[:n]
    subsets = []
    for r in range(cfg.nicv_repeats):
        sub = [rand_files[i] for i in idx[r*cfg.nicv_subset_size:(r+1)*cfg.nicv_subset_size]]
        subsets.append(sub)

    poi_sets = []
    top_values = []
    for sub in subsets:
        nicv = compute_nicv_streaming(
            _iter_traces(sub, load_trace_fn, preprocess_fn, S),
            _iter_z_from_f(sub, load_trace_fn, coeff_index=0),
            S
        )
        pois = np.argsort(nicv)[-cfg.poi_k:][::-1]
        poi_sets.append(set(map(int, pois)))
        top_values.append(float(nicv[int(pois[0])]))
    # pairwise overlap
    overlaps = []
    for i in range(len(poi_sets)):
        for j in range(i+1, len(poi_sets)):
            inter = len(poi_sets[i].intersection(poi_sets[j]))
            overlaps.append(inter / float(cfg.poi_k))
    return {
        "repeats": cfg.nicv_repeats,
        "subset_size": cfg.nicv_subset_size,
        "poi_k": cfg.poi_k,
        "top_nicv_values": top_values,
        "pairwise_overlap_frac": overlaps,
        "overlap_min": float(min(overlaps)) if overlaps else None,
        "overlap_ok": bool((min(overlaps) if overlaps else 1.0) >= cfg.poi_overlap_min),
    }


def _run_cpa_sanity(
    attack_files: List[Path],
    load_trace_fn: Callable,
    preprocess_fn: Optional[Callable],
    pois: np.ndarray,
    truth_f: np.ndarray,
    cfg: VerifyConfig,
    label_shuffle: bool = False,
    random_pois: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(cfg.seed)
    n = min(cfg.cpa_traces, len(attack_files))
    files = attack_files[:n]

    if label_shuffle:
        # shuffle truth_f across coefficients (break correct mapping but keep marginal counts)
        truth = truth_f.copy()
        rng.shuffle(truth)
    else:
        truth = truth_f

    if random_pois:
        # pick POIs uniformly at random over the trace length inferred from first file after preprocessing
        x0, _, _, _ = _load_npz_min(load_trace_fn, files[0])
        if preprocess_fn is not None:
            x0 = preprocess_fn(x0)
        S = len(x0)
        pois_use = rng.integers(0, S, size=len(pois), endpoint=False)
    else:
        pois_use = pois

    results = run_cpa_blocks(
        load_trace_fn=load_trace_fn,
        attack_files=files,
        pois=np.array(list(map(int, pois_use)), dtype=np.int32),
        truth_f=truth,
        blocks_to_test=cfg.cpa_blocks,
        k_offset=cfg.k_offset,
        preprocess_fn=preprocess_fn,
        model="hd",
        hd_prev="gi",
        T0=0.0,
        ratio_min=0.0,
    )
    ok = int(sum(int(r.get("ok", False)) for r in results))
    total = int(len(results))
    acc = ok / max(1, total)

    # confidence diagnostics
    gaps = []
    ratios = []
    for r in results:
        s0 = float(r.get("score0", np.nan))
        s1 = float(r.get("score1", np.nan))
        s255 = float(r.get("score255", np.nan))
        scores = np.array([s0, s1, s255], dtype=np.float64)
        scores = scores[np.isfinite(scores)]
        if len(scores) == 3:
            top2 = np.sort(scores)[-2:]
            gaps.append(float(top2[1] - top2[0]))
            ratios.append(float(top2[1] / (top2[0] + 1e-12)))
    return {
        "n_traces": n,
        "acc": float(acc),
        "ok": ok,
        "total": total,
        "gap_median": float(np.median(gaps)) if gaps else None,
        "ratio_median": float(np.median(ratios)) if ratios else None,
    }


def run_verification(
    outdir: Path,
    fixed_files: List[Path],
    rand_files: List[Path],
    load_trace_fn: Callable,
    preprocess_fn: Optional[Callable],
    truth_f: np.ndarray,
    pois: np.ndarray,
    S: int,
    cfg: Optional[VerifyConfig] = None,
) -> Dict[str, Any]:
    """
    Runs standard SCA functional verification on *real data* and writes artifacts into outdir.
    Returns a report dict.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cfg = cfg or VerifyConfig()
    report: Dict[str, Any] = {"config": asdict(cfg)}

    # 1) Dataset sanity
    report["dataset_fixed"] = _basic_dataset_checks(fixed_files, load_trace_fn)
    report["dataset_random"] = _basic_dataset_checks(rand_files, load_trace_fn)

    # 2) TVLA positive control (fixed vs random)
    pos_stats, t_pos = _tvla_positive_fixed_vs_random(fixed_files, rand_files, load_trace_fn, preprocess_fn, S, cfg)
    report["tvla_fixed_vs_random"] = pos_stats

    # 3) TVLA negative control (random vs random)
    if cfg.do_random_vs_random_tvla:
        neg_stats, t_neg = _tvla_control_random_vs_random(rand_files, load_trace_fn, preprocess_fn, S, cfg)
        report["tvla_random_vs_random"] = neg_stats
    else:
        t_neg = None

    # 4) NICV POI stability
    report["nicv_poi_stability"] = _nicv_poi_stability(rand_files, load_trace_fn, preprocess_fn, S, cfg)

    # 5) CPA sanity (real POIs)
    # Use random traces for CPA sanity by default (more variability)
    report["cpa_real_pois"] = _run_cpa_sanity(rand_files, load_trace_fn, preprocess_fn, pois, truth_f, cfg)

    # 6) CPA wrong-label control (should drop)
    if cfg.do_wrong_label_check:
        report["cpa_wrong_labels"] = _run_cpa_sanity(rand_files, load_trace_fn, preprocess_fn, pois, truth_f, cfg, label_shuffle=True)

    # 7) CPA random-POI control (should drop)
    if cfg.do_random_poi_cpa:
        report["cpa_random_pois"] = _run_cpa_sanity(rand_files, load_trace_fn, preprocess_fn, pois, truth_f, cfg, random_pois=True)

    # Simple pass/fail flags (not strict: real datasets vary)
    report["checks"] = {
        "tvla_positive_has_leak": bool(report["tvla_fixed_vs_random"]["exceed_points"] > 0),
        "tvla_negative_low_fp": bool((report.get("tvla_random_vs_random", {}).get("exceed_points", 0)) < 0.01 * S),
        "nicv_poi_overlap_ok": bool(report["nicv_poi_stability"]["overlap_ok"]),
        "cpa_real_above_floor": bool(report["cpa_real_pois"]["acc"] >= cfg.cpa_min_acc),
    }

    # Write report
    report_path = outdir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2))

    # Write a one-line CSV-like summary for easy copy into slides
    summary = {
        "tvla_fixed_vs_random_exceed": report["tvla_fixed_vs_random"]["exceed_points"],
        "tvla_fixed_vs_random_max_abs_t": report["tvla_fixed_vs_random"]["max_abs_t"],
        "tvla_random_vs_random_exceed": report.get("tvla_random_vs_random", {}).get("exceed_points", None),
        "nicv_overlap_min": report["nicv_poi_stability"]["overlap_min"],
        "cpa_acc_real": report["cpa_real_pois"]["acc"],
        "cpa_acc_wrong_labels": report.get("cpa_wrong_labels", {}).get("acc", None),
        "cpa_acc_random_pois": report.get("cpa_random_pois", {}).get("acc", None),
    }
    (outdir / "verification_summary.csv").write_text(
        ",".join(summary.keys()) + "\n" + ",".join("" if v is None else str(v) for v in summary.values()) + "\n"
    )

    # Optional: produce control plots
    if _HAS_VIZ:
        try:
            plot_tvla(outdir, t_pos, threshold=cfg.tvla_threshold, fname="tvla_fixed_vs_random_control.png")
            if t_neg is not None:
                plot_tvla(outdir, t_neg, threshold=cfg.tvla_threshold, fname="tvla_random_vs_random_control.png")
            # NICV plot can be re-computed on a subset for the figure
            nsub = min(cfg.nicv_subset_size, len(rand_files))
            nicv = compute_nicv_streaming(
                _iter_traces(rand_files[:nsub], load_trace_fn, preprocess_fn, S),
                _iter_z_from_f(rand_files[:nsub], load_trace_fn, coeff_index=0),
                S
            )
            plot_nicv(outdir, nicv, K=cfg.poi_k, fname="nicv_control.png")
        except Exception:
            pass

    return report
