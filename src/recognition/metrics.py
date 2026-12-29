"""Cosine similarity and verification metrics without benchmark leakage."""
from __future__ import annotations

import numpy as np


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float | np.ndarray:
    a = np.asarray(first, dtype=np.float32)
    b = np.asarray(second, dtype=np.float32)
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    return np.sum(a * b, axis=-1)


def verification_metrics(similarities, same, folds: int = 10, far_targets=(1e-3, 1e-2)) -> dict:
    scores = np.asarray(similarities, dtype=np.float64).reshape(-1)
    labels = np.asarray(same, dtype=bool).reshape(-1)
    if len(scores) != len(labels) or len(scores) < 2 or len(np.unique(labels)) < 2:
        raise ValueError("Verification needs equally sized scores and both pair classes")
    if not np.isfinite(scores).all():
        raise ValueError("Similarity scores contain non-finite values")
    thresholds = np.linspace(-1.0, 1.0, 4001)
    n_folds = max(2, min(int(folds), len(scores)))
    splits = np.array_split(np.arange(len(scores)), n_folds)
    accuracies = []
    for i, test in enumerate(splits):
        train = np.concatenate([part for j, part in enumerate(splits) if i != j])
        # Select threshold strictly on other folds, then score this fold.
        train_acc = ((scores[train, None] >= thresholds) == labels[train, None]).mean(axis=0)
        threshold = thresholds[int(np.argmax(train_acc))]
        accuracies.append(float(np.mean((scores[test] >= threshold) == labels[test])))
    negatives = scores[~labels]
    positives = scores[labels]
    roc_far = np.array([(negatives >= t).mean() for t in thresholds])
    roc_tar = np.array([(positives >= t).mean() for t in thresholds])
    roc_frr = 1.0 - roc_tar
    eer_index = int(np.argmin(np.abs(roc_far - roc_frr)))
    eer = float((roc_far[eer_index] + roc_frr[eer_index]) / 2.0)
    tar_at_far = {}
    for target in far_targets:
        eligible = roc_far <= target
        tar_at_far[str(target)] = float(roc_tar[eligible].max()) if np.any(eligible) else 0.0
    return {
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "fold_accuracies": accuracies,
        "roc_far": roc_far.tolist(),
        "roc_tar": roc_tar.tolist(),
        "roc_frr": roc_frr.tolist(),
        "eer": eer,
        "eer_threshold": float(thresholds[eer_index]),
        "tar_at_far": tar_at_far,
        "num_pairs": int(len(scores)),
        "num_same": int(labels.sum()),
        "num_different": int((~labels).sum()),
    }
