"""Evaluation helpers: regression errors, ROC-AUC and confusion matrix."""
import numpy as np


def mse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true, y_pred):
    return float(np.sqrt(mse(y_true, y_pred)))


def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def _average_ranks(values):
    order = np.argsort(values)
    ranks = np.empty(len(values), float)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def roc_auc(y_true, scores):
    y_true, scores = np.asarray(y_true, int), np.asarray(scores, float)
    positive, negative = int(y_true.sum()), int((1 - y_true).sum())
    if positive == 0 or negative == 0:
        raise ValueError("ROC-AUC needs both classes")
    ranks = _average_ranks(scores)
    return float((ranks[y_true == 1].sum() - positive * (positive + 1) / 2)
                 / (positive * negative))


def roc_curve(y_true, scores):
    y_true, scores = np.asarray(y_true, int), np.asarray(scores, float)
    thresholds = sorted(set(scores), reverse=True)
    fpr, tpr = [0.0], [0.0]
    positives, negatives = y_true.sum(), len(y_true) - y_true.sum()
    for threshold in thresholds:
        predicted = scores >= threshold
        tpr.append(float((predicted & (y_true == 1)).sum() / positives))
        fpr.append(float((predicted & (y_true == 0)).sum() / negatives))
    return np.array(fpr), np.array(tpr)


def confusion_matrix(y_true, y_pred, labels=None):
    y_true, y_pred = list(y_true), list(y_pred)
    labels = labels or sorted(set(y_true) | set(y_pred))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    index = {label: i for i, label in enumerate(labels)}
    for actual, predicted in zip(y_true, y_pred):
        matrix[index[actual], index[predicted]] += 1
    return matrix
