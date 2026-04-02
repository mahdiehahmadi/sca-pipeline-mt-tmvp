from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt

# NOTE:
# This module is intentionally "save-first": every helper writes a ready-to-use PNG (and
# for tables also CSV/LaTeX). That makes it easy to drop figures into slides.


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------
def _as_path(p: Union[str, Path]) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def savefig(path: Union[str, Path], dpi: int = 200) -> None:
    """Save current figure to path and close."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi)
    plt.close()


def save_table(
    outdir: Union[str, Path],
    name: str,
    df,
    *,
    title: Optional[str] = None,
    floatfmt: str = "{:.4f}",
    max_rows: int = 40,
    max_cols: int = 20,
) -> None:
    """Save a table as CSV + LaTeX + a PNG render (for slides)."""
    outdir = _as_path(outdir)

    # CSV
    csv_path = outdir / f"{name}.csv"
    df.to_csv(csv_path, index=False)

    # LaTeX (handy for the thesis / paper)
    tex_path = outdir / f"{name}.tex"
    try:
        df.to_latex(tex_path, index=False, float_format=lambda x: floatfmt.format(x))
    except Exception:
        # If pandas can't render something (e.g., mixed types), fall back silently.
        tex_path.write_text(df.to_string(index=False))

    # PNG render
    df_show = df.copy()
    if len(df_show) > max_rows:
        df_show = df_show.head(max_rows)
    if df_show.shape[1] > max_cols:
        df_show = df_show.iloc[:, :max_cols]

    fig, ax = plt.subplots(figsize=(min(14, 0.9 * df_show.shape[1] + 2),
                                    min(10, 0.35 * len(df_show) + 2)))
    ax.axis("off")
    if title:
        ax.set_title(title, pad=12)

    # Format floats nicely for the PNG
    def _fmt(v):
        if isinstance(v, (float, np.floating)):
            return floatfmt.format(float(v))
        return str(v)

    cell_text = [[_fmt(v) for v in row] for row in df_show.to_numpy()]
    table = ax.table(
        cellText=cell_text,
        colLabels=list(df_show.columns),
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    savefig(outdir / f"{name}.png", dpi=250)


# -----------------------------------------------------------------------------
# Trace / ROI visualization
# -----------------------------------------------------------------------------
def plot_trace_overlays(outdir: Union[str, Path], fixed_traces, rand_traces) -> None:
    outdir = _as_path(outdir)

    plt.figure()
    for x in fixed_traces:
        plt.plot(x, linewidth=1, alpha=0.6)
    plt.title("Fixed traces (overlay)")
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    savefig(outdir / "01_fixed_traces_overlay.png")

    plt.figure()
    for x in rand_traces:
        plt.plot(x, linewidth=1, alpha=0.6)
    plt.title("Random traces (overlay)")
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    savefig(outdir / "02_random_traces_overlay.png")


def plot_means(outdir: Union[str, Path], fixed_mean, rand_mean) -> None:
    outdir = _as_path(outdir)
    plt.figure()
    plt.plot(fixed_mean, label="Fixed mean")
    plt.plot(rand_mean, label="Random mean")
    plt.title("Mean trace: Fixed vs Random")
    plt.xlabel("Sample")
    plt.ylabel("Mean amplitude")
    plt.legend()
    savefig(outdir / "03_mean_fixed_vs_random.png")


def plot_roi_overlays(
    outdir: Union[str, Path],
    fixed_traces,
    rand_traces,
    roi: Tuple[int, int],
    filename: str = "roi_overlays.png",
) -> None:
    """Overlay individual traces within an ROI."""
    outdir = _as_path(outdir)
    a, b = int(roi[0]), int(roi[1])

    plt.figure()
    for x in fixed_traces:
        plt.plot(np.arange(a, b), x[a:b], alpha=0.25)
    for x in rand_traces:
        plt.plot(np.arange(a, b), x[a:b], alpha=0.25)
    plt.title(f"ROI overlays (fixed+random) [{a}:{b}]")
    plt.xlabel("sample")
    plt.ylabel("amplitude")
    savefig(outdir / filename, dpi=220)


def plot_roi_mean_std(
    outdir: Union[str, Path],
    fixed_traces,
    rand_traces,
    roi: Tuple[int, int],
    filename: str = "roi_mean_std.png",
) -> None:
    """Plot mean ± std for fixed and random within an ROI."""
    outdir = _as_path(outdir)
    a, b = int(roi[0]), int(roi[1])

    F = np.stack([x[a:b] for x in fixed_traces], axis=0)
    R = np.stack([x[a:b] for x in rand_traces], axis=0)

    xf = np.arange(a, b)
    mf, sf = F.mean(axis=0), F.std(axis=0)
    mr, sr = R.mean(axis=0), R.std(axis=0)

    plt.figure()
    plt.plot(xf, mf, label="fixed mean")
    plt.fill_between(xf, mf - sf, mf + sf, alpha=0.2)
    plt.plot(xf, mr, label="random mean")
    plt.fill_between(xf, mr - sr, mr + sr, alpha=0.2)

    plt.title(f"ROI mean ± std [{a}:{b}]")
    plt.xlabel("sample")
    plt.ylabel("amplitude")
    plt.legend()
    savefig(outdir / filename, dpi=220)


def plot_roi_marks(
    outdir: Union[str, Path],
    roi: Tuple[int, int],
    *,
    t: Optional[np.ndarray] = None,
    tvla_thr: float = 4.5,
    pois: Optional[Sequence[int]] = None,
    filename: str = "roi_marks.png",
) -> None:
    """Plot TVLA curve in ROI and mark TVLA crossings + POIs."""
    outdir = _as_path(outdir)
    a, b = int(roi[0]), int(roi[1])

    plt.figure()
    if t is not None:
        plt.plot(np.arange(a, b), t[a:b], label="TVLA t")
        plt.axhline(tvla_thr, linestyle="--", linewidth=1)
        plt.axhline(-tvla_thr, linestyle="--", linewidth=1)
        idx = np.where(np.abs(t[a:b]) >= tvla_thr)[0] + a
        if len(idx) > 0:
            plt.scatter(idx, t[idx], s=8, label="|t|>=thr")

    if pois is not None:
        pois = np.asarray(pois, dtype=int)
        pois_in = pois[(pois >= a) & (pois < b)]
        for p in pois_in:
            plt.axvline(p, linewidth=1, alpha=0.2)

    plt.title(f"ROI marks [{a}:{b}]")
    plt.xlabel("sample")
    plt.ylabel("t / marks")
    plt.legend(loc="best")
    savefig(outdir / filename, dpi=220)


# -----------------------------------------------------------------------------
# TVLA / NICV / POI plots
# -----------------------------------------------------------------------------
def plot_tvla(outdir: Union[str, Path], t: np.ndarray, threshold: float = 4.5) -> None:
    outdir = _as_path(outdir)
    plt.figure()
    plt.plot(t, label="t-value")
    plt.axhline(threshold, linestyle="--", label="±threshold")
    plt.axhline(-threshold, linestyle="--")
    plt.title("TVLA t-test per sample")
    plt.xlabel("Sample")
    plt.ylabel("t-value")
    plt.legend()
    savefig(outdir / "04_tvla.png")


def plot_nicv(outdir: Union[str, Path], nicv: np.ndarray) -> None:
    outdir = _as_path(outdir)
    plt.figure()
    plt.plot(nicv)
    plt.title("NICV per sample")
    plt.xlabel("Sample")
    plt.ylabel("NICV")
    savefig(outdir / "05_nicv.png")


def plot_pois_overlay(
    outdir: Union[str, Path],
    nicv: np.ndarray,
    t: np.ndarray,
    pois: Sequence[int],
    threshold: float = 4.5,
) -> None:
    outdir = _as_path(outdir)
    pois = np.asarray(pois, dtype=int)
    plt.figure()
    plt.plot(nicv, label="NICV")
    mask = (np.abs(t) >= threshold)
    plt.plot(np.where(mask, nicv, np.nan), linewidth=2, label="NICV where |t|>=thr")
    plt.scatter(pois, nicv[pois], s=12, label=f"POIs (K={len(pois)})")
    plt.title("POI selection: TVLA mask + NICV top-K")
    plt.xlabel("Sample")
    plt.ylabel("NICV")
    plt.legend()
    savefig(outdir / "06_pois.png")


# -----------------------------------------------------------------------------
# CPA plots + tables
# -----------------------------------------------------------------------------
def cpa_results_to_df(results) -> "np.ndarray":
    import pandas as pd  # local import to keep module lightweight
    if results is None:
        return pd.DataFrame()
    return pd.DataFrame(results)


def plot_accuracy_per_block(outdir: Union[str, Path], block_acc: Sequence[float]) -> None:
    outdir = _as_path(outdir)
    labels = [f"Block {b}" for b in range(len(block_acc))]
    plt.figure(figsize=(max(6, 0.6 * len(labels)), 3.6))
    plt.bar(labels, block_acc)
    plt.ylim(0, 1)
    plt.title("CPA accuracy per tested block")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=35, ha="right")
    savefig(outdir / "07_accuracy_per_block.png")


def plot_confusion_matrix(outdir: Union[str, Path], results) -> None:
    outdir = _as_path(outdir)
    import pandas as pd
    df = pd.DataFrame(results)
    mapping = {0: 0, 1: 1, 255: 2}
    cm = np.zeros((3, 3), dtype=int)
    for _, r in df.iterrows():
        t = mapping.get(int(r["truth"]), None)
        g = mapping.get(int(r["guess"]), None)
        if t is not None and g is not None:
            cm[t, g] += 1

    plt.figure(figsize=(4.2, 3.8))
    plt.imshow(cm)
    plt.xticks([0, 1, 2], ["0", "1", "255"])
    plt.yticks([0, 1, 2], ["0", "1", "255"])
    plt.title("Confusion matrix (truth vs guess)")
    plt.xlabel("Guess")
    plt.ylabel("Truth")
    for i in range(3):
        for j in range(3):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    savefig(outdir / "08_confusion_matrix.png")


def plot_cpa_scores(outdir: Union[str, Path], results) -> None:
    """Per-coefficient score visualizations:
    - best-score curve
    - top1-top2 gap
    - ratio curve
    - heatmap of s0/s1/s255 (sorted by i)
    """
    outdir = _as_path(outdir)
    import pandas as pd

    df = pd.DataFrame(results).copy()
    if df.empty:
        return
    df = df.sort_values(["block_id", "i"]).reset_index(drop=True)

    # best score + gap
    scores = df[["s0", "s1", "s255"]].to_numpy()
    best = scores.max(axis=1)
    top2 = np.sort(scores, axis=1)[:, -2]
    gap = best - top2

    plt.figure(figsize=(10, 3.2))
    plt.plot(df["i"].to_numpy(), best)
    plt.title("CPA: best correlation score per coefficient")
    plt.xlabel("coefficient index i")
    plt.ylabel("best |corr|")
    savefig(outdir / "09_cpa_best_score.png")

    plt.figure(figsize=(10, 3.2))
    plt.plot(df["i"].to_numpy(), gap)
    plt.title("CPA: (top1 - top2) score gap per coefficient")
    plt.xlabel("coefficient index i")
    plt.ylabel("gap")
    savefig(outdir / "10_cpa_score_gap.png")

    plt.figure(figsize=(10, 3.2))
    plt.plot(df["i"].to_numpy(), df["ratio"].to_numpy())
    plt.title("CPA: top1/top2 ratio per coefficient")
    plt.xlabel("coefficient index i")
    plt.ylabel("ratio")
    savefig(outdir / "11_cpa_ratio.png")

    # heatmap
    plt.figure(figsize=(10, 4.0))
    plt.imshow(scores.T, aspect="auto")
    plt.yticks([0, 1, 2], ["s0", "s1", "s255"])
    plt.title("CPA: correlation scores per hypothesis (rows) vs coefficient (cols)")
    plt.xlabel("coefficient index (sorted)")
    plt.colorbar(label="|corr|")
    savefig(outdir / "12_cpa_score_heatmap.png")

    # Save a concise table useful for slides
    df2 = df[["block_id", "i", "truth", "guess", "ok", "s0", "s1", "s255", "ratio"]].copy()
    save_table(outdir, "cpa_results_table", df2, title="CPA results (per coefficient)", floatfmt="{:.5f}")

    # Summary table
    summary = pd.DataFrame([{
        "n_coeffs": int(len(df)),
        "accuracy": float(df["ok"].mean()) if len(df) else 0.0,
        "mean_best_score": float(best.mean()),
        "mean_gap": float(gap.mean()),
        "mean_ratio": float(df["ratio"].mean()),
    }])
    save_table(outdir, "cpa_summary", summary, title="CPA summary", floatfmt="{:.4f}")


def write_presentation_manifest(outdir: Union[str, Path]) -> None:
    """Write a small markdown index of all generated figures (nice for slide prep)."""
    outdir = _as_path(outdir)
    pngs = sorted(outdir.glob("*.png"))
    lines = ["# Figures generated by the pipeline", ""]
    for p in pngs:
        lines.append(f"- {p.name}")
    (outdir / "FIGURES.md").write_text("\n".join(lines))
