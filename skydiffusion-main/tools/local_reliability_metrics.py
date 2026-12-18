"""Measure how well a guided blend weight predicts the better model on each patch."""
import numpy as np


def _as_array(values):
    if hasattr(values, 'detach'):
        values = values.detach().cpu().double().numpy()
    return np.asarray(values, dtype=np.float64)


def patch_diagnostics(weights, single_mse, guided_mse):
    """Positive class: guided RGB has strictly smaller patch MSE.

    An identical MSE yields no winner and is excluded from all classification
    metrics. A weight of 0.5 predicts guided. AUROC gives tied weights half
    credit. Both AUROC and balanced accuracy require examples of both classes.
    """
    weights, single_mse, guided_mse = map(_as_array, (weights, single_mse, guided_mse))
    if not weights.shape == single_mse.shape == guided_mse.shape:
        raise ValueError('Expected identical shapes for weights and both patch MSE arrays')
    if not all(np.isfinite(v).all() for v in (weights, single_mse, guided_mse)):
        raise ValueError('Patch weights and MSE must be finite')
    if np.any((weights < 0) | (weights > 1)):
        raise ValueError('Guided blend weights must lie within [0, 1]')
    if np.any(single_mse < 0) or np.any(guided_mse < 0):
        raise ValueError('Patch MSE must be nonnegative')

    guided = weights[guided_mse < single_mse]
    single = weights[single_mse < guided_mse]
    decided = guided.size + single.size
    true_guided = int(np.count_nonzero(guided >= 0.5))
    true_single = int(np.count_nonzero(single < 0.5))
    guided_recall = true_guided / guided.size if guided.size else None
    single_recall = true_single / single.size if single.size else None
    auroc = balanced = None
    if guided.size and single.size:
        sorted_negative = np.sort(single)
        lower = np.searchsorted(sorted_negative, guided, side='left')
        upper = np.searchsorted(sorted_negative, guided, side='right')
        auroc = float((lower + 0.5 * (upper - lower)).mean() / single.size)
        balanced = (guided_recall + single_recall) / 2

    return {
        'patch_count': weights.size, 'decided_count': decided,
        'tie_count': weights.size - decided, 'single_win_count': single.size,
        'guided_win_count': guided.size,
        'guided_win_fraction': guided.size / decided if decided else None,
        'correct_guided_count': true_guided, 'correct_single_count': true_single,
        'guided_recall': guided_recall, 'single_recall': single_recall,
        'auroc': auroc, 'balanced_accuracy': balanced,
        'accuracy': (true_guided + true_single) / decided if decided else None,
        'majority_accuracy': max(guided.size, single.size) / decided if decided else None,
    }
