import numpy as np
import torch

from src.metrics.base_metric import BaseMetric


def compute_det_curve(target_scores: np.ndarray, nontarget_scores: np.ndarray):
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices]))

    return frr, far, thresholds


def compute_eer(bonafide_scores: np.ndarray, spoof_scores: np.ndarray) -> float:
    frr, far, _ = compute_det_curve(bonafide_scores, spoof_scores)
    abs_diffs = np.abs(frr - far)
    min_index = np.argmin(abs_diffs)
    return float(np.mean((frr[min_index], far[min_index])))


class EERMetric(BaseMetric):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset()

    def reset(self):
        self._scores: list[float] = []
        self._labels: list[int] = []

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor, **kwargs):
        scores = (logits[:, 1] - logits[:, 0]).detach().cpu().numpy()
        self._scores.extend(scores.tolist())
        self._labels.extend(labels.detach().cpu().tolist())

        labels_np = np.asarray(self._labels)
        scores_np = np.asarray(self._scores)
        if (labels_np == 1).sum() == 0 or (labels_np == 0).sum() == 0:
            return 0.0

        eer = compute_eer(scores_np[labels_np == 1], scores_np[labels_np == 0])
        return float(eer)
