import re
from pathlib import Path
import numpy as np
import logging

logger = logging.getLogger(__name__)

TRACE_RE = re.compile(r"(traces|trace)_(\d+)\.npz$")

def list_trace_files(folder):
    folder = Path(folder)
    files = list(folder.glob("traces_*.npz")) + list(folder.glob("trace_*.npz"))
    def key(p: Path):
        m = TRACE_RE.search(p.name)
        return int(m.group(2)) if m else 10**18
    files.sort(key=key)
    logger.info(f"Found {len(files)} trace files in {folder}")
    return files

def _first_row_if_needed(a):
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[0] == 1:
        return a[0]
    return a

def _row0(a):
    a = np.asarray(a)
    if a.ndim == 2 and a.shape[0] >= 1:
        return a[0]
    return a

def load_one_npz(path):
    d = np.load(path, allow_pickle=True)

    # wave
    wave = _row0(d["wave"]).astype(np.float64)

    # f/g/y: prefer NEW keys if present, else OLD keys
    if "f" in d:
        f = _row0(d["f"]).astype(np.int16)
    else:
        f = _row0(d["dut_io_ram_f_data"]).astype(np.int16)

    if "g" in d:
        g = _row0(d["g"]).astype(np.int16)
    else:
        g = _row0(d["dut_io_ram_g_data"]).astype(np.int16)

    if "y" in d:
        y = _row0(d["y"]).astype(np.int16)
    else:
        y = _row0(d.get("dut_io_computed_data", np.zeros_like(f))).astype(np.int16)

    return wave, f, g, y


def baseline_correct_1(trace, base_start=0, base_end=800):
    baseline = trace[base_start:base_end].mean()
    return trace - baseline

def add_noise_1(trace, sigma, rng):
    return trace + rng.normal(0.0, sigma, size=trace.shape)

def jitter_roi_1(trace, roi_start, roi_end, min_shift, max_shift, rng):
    """Shift ROI by k ~ Uniform[min_shift, max_shift] (inclusive)."""
    if rng is None:
        raise ValueError("jitter_roi_1 requires rng (np.random.Generator)")
    out = trace.copy()
    k = int(rng.integers(int(min_shift), int(max_shift) + 1))
    out[int(roi_start):int(roi_end)] = np.roll(out[int(roi_start):int(roi_end)], k)
    return out


def preprocess_trace(
    x,
    *,
    base_correct=True,
    base_win=(0, 800),
    cm_noise_sigma=None,
    cm_jitter=None,
    rng=None,
):
    """
    cm_jitter formats:
      - None: no jitter
      - int: symmetric jitter over full trace (±int)
      - (min_shift, max_shift): jitter over full trace
      - (roi_start, roi_end, max_shift): symmetric ±max_shift jitter over ROI
    """
    if base_correct:
        x = baseline_correct_1(x, *base_win)

    if cm_noise_sigma is not None:
        x = add_noise_1(x, cm_noise_sigma, rng)

    if cm_jitter is not None:
        if isinstance(cm_jitter, (int, np.integer)):
            roi_start, roi_end = 0, x.shape[0]
            min_shift, max_shift = -int(cm_jitter), int(cm_jitter)
        else:
            cm_jitter = tuple(cm_jitter)
            if len(cm_jitter) == 2:
                roi_start, roi_end = 0, x.shape[0]
                min_shift, max_shift = int(cm_jitter[0]), int(cm_jitter[1])
            elif len(cm_jitter) == 3:
                roi_start, roi_end, m = int(cm_jitter[0]), int(cm_jitter[1]), int(cm_jitter[2])
                min_shift, max_shift = -m, m
            else:
                raise ValueError("cm_jitter must be int, (min,max), or (roi_start,roi_end,max_shift)")

        x = jitter_roi_1(x, roi_start, roi_end, min_shift, max_shift, rng)

    return x
