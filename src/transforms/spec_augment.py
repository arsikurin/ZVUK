import numpy as np


class SpecAugment:
    def __init__(self, max_t, n_t, max_f, n_f, replace_with, p):
        self.max_time_delta, self.time_masks = max_t, n_t
        self.max_freq_delta, self.freq_masks = max_f, n_f
        self.replace_with, self.p = replace_with, p

    def __call__(self, feat):
        if np.random.rand() > self.p:
            return feat

        D, T = feat.shape
        val = feat.mean() if self.replace_with == "mean" else 0.0

        for _ in range(self.time_masks):
            delta = np.random.randint(0, min(self.max_time_delta, T))
            t0 = np.random.randint(0, max(1, T - delta - 1))
            feat[:, t0:t0 + delta] = val

        for _ in range(self.freq_masks):
            delta = np.random.randint(0, min(self.max_freq_delta, D))
            f0 = np.random.randint(0, max(1, D - delta - 1))
            feat[f0:f0 + delta, :] = val

        return feat
