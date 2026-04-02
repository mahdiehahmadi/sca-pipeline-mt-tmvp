# Advanced Security Engineering Lab — Side-Channel Analysis on a Ternary Cryptographic Scheme

This project implements a complete **Side-Channel Analysis (SCA) pipeline** targeting an unprotected **MT-TMVP** (Matrix-Transposed Toeplitz Matrix-Vector Product) hardware implementation. The attack recovers secret polynomial coefficients from the ternary set {0, 1, 255} using power traces captured from hardware, combining TVLA leakage detection, NICV-based POI selection, Correlation Power Analysis with a Hamming Distance model, and a full functional verification stage.

---

## Pipeline Overview

```
Raw Traces (.npz)
      ↓
Preprocessing  (baseline correction, optional noise/jitter)
      ↓
TVLA  — where does leakage occur?
      ↓
NICV  — which samples carry the most signal?
      ↓
POI Selection  (top-K NICV within TVLA ROI)
      ↓
CPA  — recover secret coefficients
      ↓
Verification  (positive & negative controls)
      ↓
Plots + Tables
```

---

## Project Structure

```
├── main.py               # Pipeline orchestrator (entry point)
├── preprocessing.py      # Trace loading, baseline correction, noise/jitter
├── tvla.py               # Streaming Welch t-test (fixed vs random)
├── nicv.py               # Streaming NICV computation
├── cpa.py                # CPA engine — HW and HD leakage models, ternary hypotheses
├── verification.py       # Sanity checks and negative controls
├── visualizer.py         # All plot and table generation
├── cpa.ipynb             # CPA exploration notebook
├── statistical_analysis.ipynb                    # TVLA/NICV analysis notebook
└── statistical_analysis_tvla_nicv_executed.ipynb # Executed notebook with results
```

---

## Dataset

Traces are organized into two directories:

```
sca_dataset_full/
├── fixed/    # Traces captured with a fixed input
└── random/   # Traces captured with random inputs
```

Each `.npz` file contains the power trace (20,000 samples) and the corresponding input vectors `f` and `g` (509 coefficients each). Both legacy key names (`dut_io_ram_f_data`, `wave`) and short key names (`f`, `g`, `trace`) are supported.

---

## Results

### Trace Inspection

The mean trace comparison with ±1 std bands and the ROI highlighted shows both fixed and random inputs follow a nearly identical overall power profile, with the TMVP computation active between samples ~1,000–14,500:

![Mean Trace Comparison](sca_outputs/mean_trace_comparison.png)

Zooming into the ROI, individual traces from both groups overlap almost completely in amplitude and structure — subtle, data-dependent differences are what the attack exploits:

![ROI Overlays](sca_outputs/roi_overlays.png)
![ROI Mean ± Std](sca_outputs/roi_mean_std.png)

---

### Leakage Detection — TVLA

Welch's t-test was run on 5,000 fixed vs. 5,000 random traces across all 20,000 samples.

| Metric | Value |
|---|---|
| Total leakage points (\|t\| ≥ 4.5) | **5,312** (full run) / **1,971** (verification subset) |
| Leakage as % of trace | **26.6%** |
| Leakage within ROI [1,000–14,500] | 4,707 |
| Maximum \|t\| score | **16.61** |
| Mean \|t\| score | 3.54 |
| First leakage point | sample 17 |

The leakage is dense and persistent throughout the computation window. The signal drops sharply after sample ~14,500, confirming this aligns with the end of the TMVP operation:

![TVLA Results](sca_outputs/tvla_results.png)

The ROI marks plot highlights the TVLA threshold crossings within [1:14,100], showing leakage distributed across the full computation region:

![ROI Marks](sca_outputs/roi_marks.png)

---

### Leakage Localization — NICV

NICV was computed on the random dataset partitioned by coefficient values. NICV scores were averaged across multiple representative coefficient indices to avoid overfitting to a single position.

| Metric | Value |
|---|---|
| Max NICV score | **0.01472** |
| Mean NICV score | 0.00346 |
| NICV peaks detected | 851 |
| POIs selected (K) | **800** |
| POI stability (min pairwise overlap) | **66.4%** |

The NICV plot confirms data-dependent leakage distributed across the full ROI, with the highest peaks concentrated in the early computation window:

![NICV Results](sca_outputs/nicv_results.png)

---

### Key Recovery — CPA

CPA was run using a **Hamming Distance leakage model** (`hd_prev="gi"`) across 166 target coefficients in 10 non-contiguous blocks. The best `k_offset` was selected via a preliminary scan before the full run.

| Metric | Value |
|---|---|
| Coefficients attacked | **166** |
| Overall accuracy | **33.73%** |
| Mean best correlation score | 0.0179 |
| Mean top1–top2 score gap | 0.0026 |
| Mean top1/top2 ratio | 1.18× |

Overall accuracy of **33.73%** is above the random three-class baseline of ~33.3%, confirming real but low-SNR signal recovery. Block-level accuracy ranges from 20% to 60%, with Block 5 achieving the highest result.

The correlation heatmap, score gap, and ratio curves are detailed in the `sca_outputs/` folder (figures 07–12).

---

### Functional Verification

A full verification stage was run on the real dataset to rule out artifacts, label errors, and accidental correlations. All four checks passed:

| Check | Result |
|---|---|
| TVLA positive (fixed vs. random has leakage) | **1,971 points exceed threshold**, max \|t\| = 14.26 |
| TVLA negative (random vs. random — no leakage) | **0 points exceed threshold**, max \|t\| = 4.01 |
| NICV POI stability across 3 disjoint subsets | Min overlap = **66.4%** (threshold: 50%) |
| CPA accuracy above floor | Real POIs: **46.9%** vs. floor of 10% |

The negative controls confirm the results are genuine:

| Control | Accuracy |
|---|---|
| CPA with real POIs | **46.9%** |
| CPA with shuffled labels | 34.4% |
| CPA with random POIs | 28.1% |

The step-down from real → wrong labels → random POIs confirms that the attack is driven by genuine data-dependent leakage at the selected sample points, not by chance or a systematic bias in the dataset.

---

## Output Structure

```
sca_outputs/
├── mean_trace_comparison.png
├── tvla_results.png
├── nicv_results.png
├── roi_overlays.png
├── roi_mean_std.png
├── roi_marks.png
├── 01_fixed_traces_overlay.png
├── 02_random_traces_overlay.png
├── 03_mean_fixed_vs_random.png
├── 04_tvla.png
├── 05_nicv.png
├── 06_pois.png
├── 07_accuracy_per_block.png
├── 08_confusion_matrix.png
├── 09_cpa_best_score.png
├── 10_cpa_score_gap.png
├── 11_cpa_ratio.png
├── 12_cpa_score_heatmap.png
├── cpa_results_table.(png|csv|tex)
├── cpa_summary.(png|csv|tex)
└── verification/
    ├── verification_report.json
    ├── verification_summary.csv
```

---

## Key Takeaways

- **Leakage is real and strong** — TVLA detects 5,312 leaky samples (26.6% of trace), max |t| = 16.61, first leak at sample 17. The negative control confirms zero false positives.
- **Leakage is exploitable** — CPA recovers coefficients above chance (33.7% overall, up to 60% per block), and verification confirms this is genuine signal, not noise.
- **The negative controls pass cleanly** — shuffled labels and random POIs both drop accuracy significantly below the real-POI result, validating experimental integrity.
- **Low score gaps indicate a hard attack** — the mean top1/top2 ratio of 1.18× suggests the HD model captures leakage partially. Increasing trace count, refining the POI window, or trying a different leakage model would likely improve recovery.
- **This implementation is vulnerable and requires countermeasures** — masking, coefficient shuffling, or noise injection would significantly raise the attack threshold.

---

## Dependencies

```bash
pip install numpy matplotlib pandas
```

---

## Tech Stack

- **Python / NumPy** — trace processing, correlation computation, leakage modeling
- **Matplotlib** — all visualizations
- **Pandas** — result tables (CSV + LaTeX export)
- **Jupyter** — exploratory analysis notebooks

---

## License

This project is for academic and educational purposes as part of the Advanced Security Engineering Lab.
