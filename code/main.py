from pathlib import Path
import numpy as np
import logging

from preprocessing import list_trace_files, preprocess_trace
from tvla import compute_tvla_streaming
from nicv import compute_nicv_streaming
from cpa import run_cpa_blocks

from visualizer import (
    plot_trace_overlays, plot_means, plot_tvla,
    plot_nicv, plot_pois_overlay,
    plot_accuracy_per_block, plot_confusion_matrix,
    plot_roi_overlays, plot_roi_mean_std, plot_roi_marks,
    plot_cpa_scores, write_presentation_manifest,
)

from verification import run_verification, VerifyConfig


# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


# Robust loader (works for OLD dataset files; tolerates "wave"/"trace" keys)
def load_one_npz(path: Path):
    d = np.load(path, allow_pickle=True)

    # wave / trace
    if "wave" in d:
        wave = d["wave"]
    elif "trace" in d:
        wave = d["trace"]
    else:
        raise KeyError(f"{path}: missing wave/trace")

    wave = wave.astype(np.float64)
    if wave.ndim == 2:
        wave = wave[0]  # stored as (1,S)

    # f,g,y keys
    def get_arr(keys):
        for k in keys:
            if k in d:
                a = d[k].astype(np.int16)
                if a.ndim == 2:
                    a = a[0]
                return a
        return None

    f = get_arr(["dut_io_ram_f_data", "f"])
    g = get_arr(["dut_io_ram_g_data", "g"])
    y = get_arr(["dut_io_computed_data", "y"])

    if f is None or g is None:
        raise KeyError(f"{path}: missing f/g arrays")

    if y is None:
        y = np.zeros_like(f, dtype=np.int16)

    return wave, f, g, y


# Iterators for streaming TVLA / NICV
#
def iter_traces(files, preprocess_fn=None):
    for p in files:
        x, _, _, _ = load_one_npz(p)
        if preprocess_fn is not None:
            x = preprocess_fn(x)
        yield x

def best_tvla_window(t, W=1200):
    """Return (start,end) of length-W window maximizing sum(|t|)."""
    a = np.abs(t).astype(np.float64)
    if W >= len(a):
        return 0, len(a)
    cs = np.cumsum(a)
    # window sum from i..i+W-1 = cs[i+W-1] - cs[i-1]
    win = cs[W-1:] - np.concatenate(([0.0], cs[:-W]))
    start = int(np.argmax(win))
    return start, start + W


def iter_z_from_f(files, coeff_index=0):
    """NICV needs z in {0,1,255}. Use f[coeff_index] from each trace."""
    for p in files:
        _, f, _, _ = load_one_npz(p)
        yield int(f[coeff_index])


#
# Metrics helper
#
def accuracy_per_block(results, blocks_to_test):
    """Return accuracy per block_id in same order as blocks_to_test."""
    acc = []
    for bid in range(len(blocks_to_test)):
        r = [x for x in results if x.get("block_id", None) == bid]
        acc.append(0.0 if not r else sum(int(x["ok"]) for x in r) / len(r))
    return acc


#
# Main
#
def main():
    logger.info("=" * 80)
    logger.info("Starting SCA Pipeline (OLD fixed/random only + ROI POIs + k_offset scan)")
    logger.info("=" * 80)

    outdir = Path("sca_outputs")
    outdir.mkdir(exist_ok=True)


    # OLD dataset paths (fixed + random only)
    fixed_dir = "/Users/mahshid/Downloads/sca_dataset_full/fixed"
    rand_dir  = "/Users/mahshid/Downloads/sca_dataset_full/random"

    fixed_files = list_trace_files(fixed_dir)
    rand_files  = list_trace_files(rand_dir)

    if len(fixed_files) == 0:
        raise FileNotFoundError(f"No trace files found in fixed_dir: {fixed_dir}")
    if len(rand_files) == 0:
        raise FileNotFoundError(f"No trace files found in rand_dir: {rand_dir}")

    # Detect trace length + number of coefficients from one random trace
    x0, f0, g0, y0 = load_one_npz(rand_files[0])
    S = len(x0)
    ncoeff = len(f0)
    logger.info(f"Detected S={S}, coeffs={ncoeff}")

    # Basic sanity check: fixed & random should match sample length
    xF, fF, gF, yF = load_one_npz(fixed_files[0])
    if len(xF) != S:
        raise ValueError(f"Sample length mismatch: fixed S={len(xF)} vs random S={S}")

    seed = 42
    rng = np.random.default_rng(seed)

    # Preprocessing (baseline only, stable for TVLA/NICV/CPA)
    def preprocess_baseline(x):
        return preprocess_trace(
            x,
            base_correct=True,
            base_win=(0, 800),
            cm_noise_sigma=None,
            cm_jitter=None,
            rng=rng
        )

    # Optional overlays (small number only)
    fixed_overlay = [preprocess_baseline(load_one_npz(p)[0]) for p in fixed_files[:15]]
    rand_overlay  = [preprocess_baseline(load_one_npz(p)[0]) for p in rand_files[:15]]
    plot_trace_overlays(outdir, fixed_overlay, rand_overlay)


    # [1] TVLA (OLD dataset)
    logger.info("\n[1] TVLA on OLD dataset")
    tvla_thr = 4.5
    n_fixed_tvla = min(10000, len(fixed_files))
    n_rand_tvla  = min(10000, len(rand_files))

    t, rs_f, rs_r = compute_tvla_streaming(
        iter_traces(fixed_files[:n_fixed_tvla], preprocess_baseline),
        iter_traces(rand_files[:n_rand_tvla], preprocess_baseline),
        S
    )

    tvla_peaks = int(np.sum(np.abs(t) >= tvla_thr))
    logger.info(f"TVLA |t|>={tvla_thr} points: {tvla_peaks}")
    if tvla_peaks > 0:
        leak_idx = np.where(np.abs(t) >= tvla_thr)[0]
        idx_max = int(np.argmax(np.abs(t)))
        logger.info(
            f"Leak span: {int(leak_idx[0])}..{int(leak_idx[-1])}, "
            f"max|t|={float(np.abs(t[idx_max])):.3f}"
        )

    plot_means(outdir, rs_f.mean, rs_r.mean)
    plot_tvla(outdir, t, threshold=tvla_thr)

    roi_start, roi_end = best_tvla_window(t, W=1200)
    logger.info(f"Selected TVLA window ROI: {roi_start}..{roi_end} (W=1200)")

    # Build ROI mask directly from TVLA threshold
    roi_idx = np.where(np.abs(t) >= tvla_thr)[0]
    logger.info(f"TVLA ROI points: {len(roi_idx)}")
    if len(roi_idx) == 0:
        logger.warning("No TVLA ROI points found; fallback to full trace for POIs.")

    # [2] NICV (OLD dataset report)
    logger.info("\n[2] NICV on OLD dataset (report)")
    n_rand_nicv_old = min(20000, len(rand_files))

    nicv_old = compute_nicv_streaming(
        iter_traces(rand_files[:n_rand_nicv_old], preprocess_baseline),
        iter_z_from_f(rand_files[:n_rand_nicv_old], coeff_index=0),
        S
    )

    K_old = 800
    pois_old = np.argsort(nicv_old)[-K_old:]
    pois_old.sort()
    logger.info(f"OLD POIs K={len(pois_old)}, span {int(pois_old.min())}..{int(pois_old.max())}")

    plot_nicv(outdir, nicv_old)
    plot_pois_overlay(outdir, nicv_old, t, pois_old, threshold=tvla_thr)

    # [3] Selecting CPA dataset (OLD random)
    logger.info("\n[3] Selecting CPA dataset (OLD random)")
    cpa_files = rand_files
    logger.info(f"Using OLD random dataset for CPA: {len(cpa_files)} traces")

    # [4] NICV for CPA POIs (multi-index averaging + ROI restriction)
    logger.info("\n[4] NICV on CPA dataset (POIs for CPA)")

    n_nicv_cpa = min(40000, len(cpa_files))

    # Choose several representative coeff indices to avoid overfitting to f[0]
    nicv_indices = [0, 1, 2, 8, 16, 32, 64, 128, 256, ncoeff - 1]
    nicv_indices = sorted({i for i in nicv_indices if 0 <= i < ncoeff})
    logger.info(f"NICV averaging over coeff indices: {nicv_indices}")

    nicv_stack = []
    for idx in nicv_indices:
        logger.info(f"  Computing NICV using f[{idx}] ...")
        nicv_i = compute_nicv_streaming(
            iter_traces(cpa_files[:n_nicv_cpa], preprocess_baseline),
            iter_z_from_f(cpa_files[:n_nicv_cpa], coeff_index=idx),
            S
        )
        nicv_stack.append(nicv_i)

    nicv_cpa = np.mean(np.stack(nicv_stack, axis=0), axis=0)
    plot_nicv(outdir, nicv_cpa)

    # Select POIs: top-K NICV within TVLA ROI (fallback: whole trace)
    K_pois = 800  # start 200 inside a compact window
    cand = np.arange(roi_start, roi_end, dtype=np.int64)
    pois = cand[np.argsort(nicv_cpa[cand])[-K_pois:]]
    pois.sort()
    logger.info(
        f"CPA POIs K={len(pois)}, ROI span {roi_start}..{roi_end}, selected span {int(pois.min())}..{int(pois.max())}")

    # [5] k_offset scan (small, fast) then full CPA (HD model)
    logger.info("\n[5] CPA (k_offset scan + full run)")

    # Small scan first
    scan_blocks = ((0, 96),)  # instead of (0,32)
    scan_traces = 20000  # instead of 15000 (still quick)
    offset_candidates = [1, 2, 4, 8, 16, 32]

    #offset_candidates = [1, 2, 4, 8, 16, 32]
    #scan_blocks = ((0, 32),)
    #scan_traces = min(15000, len(cpa_files))
    attack_scan = cpa_files[:scan_traces]

    _, truth_f, _, _ = load_one_npz(attack_scan[0])

    best_off = None
    best_acc = -1.0

    for off in offset_candidates:
        res = run_cpa_blocks(
            load_trace_fn=load_one_npz,
            attack_files=attack_scan,
            pois=pois,
            truth_f=truth_f,
            blocks_to_test=scan_blocks,
            block_size=5000,
            k_offset=off,
            T0=0.0,
            ratio_min=1.0,
            preprocess_fn=preprocess_baseline,
            model="hd",
            hd_prev="gi",
        )
        acc = (sum(int(r["ok"]) for r in res) / len(res)) if len(res) > 0 else 0.0
        logger.info(f"[k_offset scan] off={off}: acc={100*acc:.1f}% on blocks {scan_blocks}")
        if acc > best_acc:
            best_acc = acc
            best_off = off

    k_offset = best_off if best_off is not None else 16
    logger.info(f"Selected k_offset={k_offset} (scan-best acc={100*best_acc:.1f}%)")

    # Full CPA run
    n_cpa = min(40000, len(cpa_files))
    attack_files = cpa_files[:n_cpa]

    blocks_to_test = (
        (0, 32),  # coeffs 0..31
        (32, 64),  # coeffs 32..63
        (64, 96),  # coeffs 64..95
        (140, 150),
        (190, 200),
        (215, 225),
        (340, 350),
        (400, 410),
        (477, 487),
        (499, 509),
    )

    # No gating baseline (you can tighten later once accuracy improves)
    T0 = 0.015
    ratio_min = 1.0

    results = run_cpa_blocks(
        load_trace_fn=load_one_npz,
        attack_files=attack_files,
        pois=pois,
        truth_f=truth_f,
        blocks_to_test=blocks_to_test,
        block_size=10000,
        k_offset=k_offset,
        T0=T0,
        ratio_min=ratio_min,
        preprocess_fn=preprocess_baseline,
        model="hd",
        hd_prev="gi",
    )

    roi = (1, 14100)

    fixed_vis = [preprocess_baseline(load_one_npz(p)[0]) for p in fixed_files[:30]]
    rand_vis  = [preprocess_baseline(load_one_npz(p)[0]) for p in rand_files[:30]]

    plot_roi_overlays(outdir, fixed_vis, rand_vis, roi)
    plot_roi_mean_std(outdir, fixed_vis, rand_vis, roi)
    plot_roi_marks(outdir, roi, t=t, tvla_thr=tvla_thr, pois=pois_old)

    # Extra CPA visuals + tables for the presentation
    plot_cpa_scores(outdir, results)

    # Write an index of figures to quickly pick slide assets
    write_presentation_manifest(outdir)

    logger.info("\n[6] Functional Verification (controls + sanity checks)")

    verify_dir = outdir / "verification"
    verify_cfg = VerifyConfig(
        tvla_threshold=tvla_thr,
        k_offset=k_offset,
        poi_k=int(K_pois),
        # verify first tile by default (fast + meaningful)
        cpa_blocks=((0, 32),),
        # keep these moderate so verification runs quickly
        n_control_traces=min(5000, len(rand_files)),
        nicv_subset_size=min(5000, len(rand_files)),
        cpa_traces=min(20000, len(rand_files)),
        # sanity floors (real data varies; controls are the real “check”)
        cpa_min_acc=0.10,
        do_wrong_label_check=True,
        do_random_vs_random_tvla=True,
        do_random_poi_cpa=True,
        seed=seed,
    )

    verification_report = run_verification(
        outdir=verify_dir,
        fixed_files=fixed_files,
        rand_files=rand_files,
        load_trace_fn=load_one_npz,
        preprocess_fn=preprocess_baseline,
        truth_f=truth_f,
        pois=pois,
        S=S,
        cfg=verify_cfg,
    )

    logger.info("Verification flags:")
    for k, v in verification_report["checks"].items():
        logger.info(f"  {k}: {v}")

    logger.info(f"Verification artifacts saved to: {verify_dir.resolve()}")

    # CPA summary + plots
    ok = int(sum(int(r["ok"]) for r in results))
    total = len(results) if results is not None else 0
    pct = (100.0 * ok / total) if total > 0 else 0.0
    logger.info(f"CPA summary: {ok}/{total} correct ({pct:.1f}%)")

    block_acc = accuracy_per_block(results, blocks_to_test)
    plot_accuracy_per_block(outdir, block_acc)
    plot_confusion_matrix(outdir, results)

    logger.info(f"Plots saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
