import numpy as np
import logging

logger = logging.getLogger(__name__)

# Hamming weight lookup table
_HW = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.float64)


def _corr_max_abs(x_pois_centered, x_pois_denom, l):
    """
    Compute max absolute Pearson correlation between leakage vector l and each POI column in x_pois_centered.
    x_pois_centered: (N, P) float64, already mean-centered
    x_pois_denom: (P,) float64 = sqrt(sum(xc^2)) per column
    l: (N,) float64
    """
    lc = l - l.mean()
    lden = np.sqrt(np.sum(lc * lc)) + 1e-18
    # corr per POI: (lc @ xc) / (lden * denom)
    num = lc @ x_pois_centered  # (P,)
    corr = num / (lden * x_pois_denom + 1e-18)
    # return best absolute correlation and (signed) best corr
    idx = int(np.argmax(np.abs(corr)))
    return float(np.abs(corr[idx])), float(corr[idx])


def run_cpa_blocks(
    *,
    load_trace_fn,
    attack_files,
    pois,
    truth_f,
    blocks_to_test=((0, 10),),
    block_size=2000,   # kept for API compatibility
    k_offset=16,
    T0=0.012,
    ratio_min=1.10,
    preprocess_fn=None,
    model="hd",         # "hw" or "hd"
    hd_prev="gi",       # "gi" or "gj"
):
    """
    CPA for ternary f in {0,1,255}.

    Intermediate:
      s_i = (g[i] + g[i+k_offset]) mod 256
      v(fi) = 0 if fi=0, s if fi=1, (256-s) mod 256 if fi=255

    Leakage models:
      - model="hw": leakage = HW(v)
      - model="hd": leakage = HW(prev XOR v), with prev = g[i] (hd_prev="gi") or g[i+k] (hd_prev="gj")

    Returns list of dicts:
      block_id, i, guess, truth, ok, s0, s1, s255, ratio
    """
    pois = np.asarray(pois, dtype=np.int64)
    P = len(pois)
    N = len(attack_files)
    if N == 0:
        return []

    logger.info(f"[CPA] Preloading {N} traces at POIs={P} ...")

    # Preload POI samples and g vectors
    X = np.empty((N, P), dtype=np.float64)
    G = np.empty((N, len(truth_f)), dtype=np.int16)

    for ti, path in enumerate(attack_files):
        x, f, g, y = load_trace_fn(path)
        if preprocess_fn is not None:
            x = preprocess_fn(x)
        X[ti, :] = x[pois]
        G[ti, :] = g

    # Center X per POI column for correlation
    Xc = X - X.mean(axis=0, keepdims=True)
    Xden = np.sqrt(np.sum(Xc * Xc, axis=0)) + 1e-18  # (P,)

    results = []

    total_coeffs = sum((b[1] - b[0]) for b in blocks_to_test)
    done = 0

    for block_id, (b0, b1) in enumerate(blocks_to_test):
        logger.info(f"[CPA] Block {block_id}: coeffs [{b0},{b1})")
        for i in range(b0, b1):
            done += 1

            gi = G[:, i].astype(np.int32)
            gj = G[:, (i + k_offset) % G.shape[1]].astype(np.int32)
            s = (gi + gj) & 0xFF  # (N,)

            # v hypotheses
            v0   = np.zeros_like(s, dtype=np.uint8)
            v1   = s.astype(np.uint8)
            v255 = ((256 - s) & 0xFF).astype(np.uint8)

            if model == "hw":
                l0   = _HW[v0]
                l1   = _HW[v1]
                l255 = _HW[v255]
            elif model == "hd":
                if hd_prev == "gi":
                    prev = gi.astype(np.uint8)
                elif hd_prev == "gj":
                    prev = gj.astype(np.uint8)
                else:
                    raise ValueError("hd_prev must be 'gi' or 'gj'")

                l0   = _HW[np.bitwise_xor(prev, v0)]
                l1   = _HW[np.bitwise_xor(prev, v1)]
                l255 = _HW[np.bitwise_xor(prev, v255)]
            else:
                raise ValueError("model must be 'hw' or 'hd'")

            s0, _   = _corr_max_abs(Xc, Xden, l0)
            s1, _   = _corr_max_abs(Xc, Xden, l1)
            s255, _ = _corr_max_abs(Xc, Xden, l255)

            score_map = {0: s0, 1: s1, 255: s255}
            best = max(score_map, key=score_map.get)
            best_score = score_map[best]
            second_score = sorted(score_map.values(), reverse=True)[1]
            ratio = best_score / (second_score + 1e-18)

            # decision gating (keep simple & symmetric)
            if best_score < T0 or ratio < ratio_min:
                guess = best  # still return best; don't force 0 (HD doesn't have a "special" 0)
            else:
                guess = best

            truth = int(truth_f[i])
            ok = (guess == truth)

            results.append({
                "block_id": int(block_id),
                "i": int(i),
                "guess": int(guess),
                "truth": truth,
                "ok": bool(ok),
                "s0": float(s0),
                "s1": float(s1),
                "s255": float(s255),
                "ratio": float(ratio),
            })

            if (done % 10) == 0 or done == total_coeffs:
                logger.info(
                    f"[CPA] i={i} ({done}/{total_coeffs}) "
                    f"guess={guess} truth={truth} ok={ok} "
                    f"s0={s0:.6f} s1={s1:.6f} s255={s255:.6f} ratio={ratio:.3f}"
                )

    return results

