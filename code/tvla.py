import numpy as np
import logging

logger = logging.getLogger(__name__)

class RunningStats:
    def __init__(self, n_features):
        self.n = 0
        self.mean = np.zeros(n_features, dtype=np.float64)
        self.M2 = np.zeros(n_features, dtype=np.float64)

    def update(self, x):
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.M2 += delta * (x - self.mean)

    def var(self, ddof=1):
        if self.n <= ddof:
            return np.full_like(self.mean, np.nan)
        return self.M2 / (self.n - ddof)

def tvla_from_stats(fixed: RunningStats, rand: RunningStats):
    v1 = fixed.var(ddof=1)
    v2 = rand.var(ddof=1)
    n1, n2 = fixed.n, rand.n
    return (fixed.mean - rand.mean) / np.sqrt(v1/n1 + v2/n2 + 1e-18)

def compute_tvla_streaming(load_iter_fixed, load_iter_rand, S):
    """
    load_iter_fixed, load_iter_rand are iterators yielding traces x of shape (S,).
    """
    logger.info("Computing TVLA statistics...")
    rs_f = RunningStats(S)
    rs_r = RunningStats(S)

    logger.info("  Processing fixed traces...")
    trace_count = 0
    for x in load_iter_fixed:
        rs_f.update(x)
        trace_count += 1
    logger.info(f"  Completed: {trace_count} fixed traces processed")

    logger.info("  Processing random traces...")
    trace_count = 0
    for x in load_iter_rand:
        rs_r.update(x)
        trace_count += 1
    logger.info(f"  Completed: {trace_count} random traces processed")

    logger.info("  Computing t-statistic...")
    t = tvla_from_stats(rs_f, rs_r)
    logger.info("TVLA computation completed")
    return t, rs_f, rs_r
