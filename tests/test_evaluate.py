"""Tests for evaluation metric computation functions."""

import numpy as np

from src.evaluate import (
    compute_brier_score,
    compute_optimal_f1,
    compute_pr_auc,
    compute_roc_auc,
)


def test_roc_auc_known_input() -> None:
    """Verify ROC-AUC computation against known inputs.

    Tests two cases:
    - Perfect separation (AUC = 1.0): all positive samples have higher
      predicted probability than all negative samples.
    - Random predictions (AUC ~ 0.5): predicted probabilities are
      uncorrelated with the true labels.
    """
    # Perfect separation: all positives scored higher than all negatives
    y_true_perfect = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred_perfect = np.array([0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9])

    auc_perfect = compute_roc_auc(y_true_perfect, y_pred_perfect)
    assert abs(auc_perfect - 1.0) < 0.001, (
        f"Expected AUC=1.0 for perfect separation, got {auc_perfect}"
    )

    # Random: predictions are essentially a coin flip
    y_true_random = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    y_pred_random = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

    auc_random = compute_roc_auc(y_true_random, y_pred_random)
    assert abs(auc_random - 0.5) < 0.001, (
        f"Expected AUC=0.5 for random predictions, got {auc_random}"
    )


def test_pr_auc_known_input() -> None:
    """Verify PR-AUC computation against known inputs.

    Perfect separation should yield a PR-AUC of 1.0.
    """
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9])

    pr_auc = compute_pr_auc(y_true, y_pred)
    assert abs(pr_auc - 1.0) < 0.001, (
        f"Expected PR-AUC=1.0 for perfect separation, got {pr_auc}"
    )


def test_brier_score_known_input() -> None:
    """Verify Brier score computation against known inputs.

    Perfect predictions (probabilities match labels exactly) should yield
    a Brier score of 0.0.
    """
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.0, 0.0, 1.0, 1.0])

    brier = compute_brier_score(y_true, y_pred)
    assert abs(brier - 0.0) < 0.001, (
        f"Expected Brier=0.0 for perfect predictions, got {brier}"
    )


def test_optimal_f1_known_input() -> None:
    """Verify optimal F1 computation returns a valid score and threshold.

    With perfect separation, the optimal F1 should be 1.0.
    """
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([0.1, 0.2, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9])

    f1, threshold = compute_optimal_f1(y_true, y_pred)
    assert f1 > 0.9, f"Expected high F1 for perfect separation, got {f1}"
    assert 0.0 < threshold < 1.0, f"Threshold should be in (0, 1), got {threshold}"
