import numpy as np
import logging
from tvla import RunningStats

logger = logging.getLogger(__name__)

Z_INDEX = {0: 0, 1: 1, 255: 2}

class RunningNICV:
    def __init__(self, n_features):
        self.total = RunningStats(n_features)
        self.count = np.zeros(3, dtype=np.int64)
        self.sum_by_z = np.zeros((3, n_features), dtype=np.float64)

    def update(self, x, z):
        self.total.update(x)
        zi = Z_INDEX.get(int(z), None)
        if zi is None:
            return
        self.count[zi] += 1
        self.sum_by_z[zi] += x

    def compute(self):
        mu_z = np.zeros_like(self.sum_by_z)
        for i in range(3):
            if self.count[i] > 0:
                mu_z[i] = self.sum_by_z[i] / self.count[i]

        N = self.count.sum()
        p = self.count / max(N, 1)
        mu = (p[:, None] * mu_z).sum(axis=0)
        var_cond_mean = (p[:, None] * (mu_z - mu) ** 2).sum(axis=0)

        var_total = self.total.var(ddof=0)
        return var_cond_mean / (var_total + 1e-18)

def compute_nicv_streaming(load_iter_rand, z_iter, S):
    """
    load_iter_rand yields traces x (S,)
    z_iter yields z in {0,1,255}
    """
    logger.info("Computing NICV statistics...")
    rn = RunningNICV(S)

    trace_count = 0
    for x, z in zip(load_iter_rand, z_iter):
        rn.update(x, z)
        trace_count += 1

    logger.info(f"  Completed: {trace_count} traces processed")
    logger.info(f"  Z-value distribution: 0={rn.count[0]}, 1={rn.count[1]}, 255={rn.count[2]}")
    logger.info("  Computing NICV scores...")
    nicv = rn.compute()
    logger.info("NICV computation completed")
    return nicv
