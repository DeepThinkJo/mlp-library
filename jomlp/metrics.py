import numpy as np

def mse(true, pred):
    return np.mean((true - pred) ** 2)

def mae(true, pred):
    return np.mean(np.abs(true - pred))

def rmse(true, pred):
    return np.sqrt(mse(true, pred))

def r2(true, pred):
    sse = np.sum((true - pred) ** 2)
    sst = np.sum((true - np.mean(true)) ** 2)
    if sst == 0: return np.nan
    return 1 - sse / sst

# must be used for binary classification model
# target value of each sample has shape (1, 1)
def accuracy_binary(true, pred, threshold=0.5):
    pred = (pred >= threshold).astype(int)
    return np.mean(pred == true)

def precision_binary(true, pred, threshold=0.5):
    pred = (pred >= threshold).astype(int)
    tp = np.sum((pred == true) & (true == 1))
    fp = np.sum((pred != true) & (pred == 0))
    if tp + fp == 0:
        return 0.0
    return tp / (tp + fp)

def recall_binary(true, pred, threshold=0.5):
    pred = (pred >= threshold).astype(int)
    tp = np.sum((pred == true) & (pred == 1))
    fn = np.sum((pred != true) & (pred == 0))
    if tp + fn == 0:
        return 0.0
    return tp / (tp + fn)

def f1_score_binary(true, pred, threshold=0.5):
    precision = precision_binary(true, pred, threshold)
    recall = recall_binary(true, pred, threshold)
    if precision + recall == 0:
        return 0.0
    return 2 * (precision * recall) / (precision + recall)

# must be used for multiclass classification model
# target value of each sample has shape (1, C)
def confusion_matrix_multiclass(true, pred):
    num_classes = true.shape[1]
    true = np.argmax(true, axis=1)
    pred = np.argmax(pred, axis=1)
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(confusion_matrix, (true, pred), 1)
    return confusion_matrix

def accuracy_multiclass(true, pred):
    return np.mean(np.argmax(true, axis=1) == np.argmax(pred, axis=1))

def precision_multiclass(true, pred, average="macro"):
    num_classes = true.shape[1]
    cm = confusion_matrix_multiclass(true, pred)
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    if average == "macro":
        return np.mean(np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0))
    elif average == "micro":
        sum_tp = np.sum(tp)
        sum_fp = np.sum(fp)
        if sum_tp + sum_fp == 0:
            return 0.0
        return sum_tp / (sum_tp + sum_fp)
    elif average == "weighted":
        support = np.sum(cm, axis=1)
        class_precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) != 0)
        return np.average(class_precision, weights=support)
    else:
        raise ValueError("Undefined average method.")

def recall_multiclass(true, pred, average="macro"):
    num_classes = true.shape[1]
    cm = confusion_matrix_multiclass(true, pred)
    tp = np.diag(cm)
    fn = np.sum(cm, axis=1) - tp
    if average == "macro":
        return np.mean(np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0))
    elif average == "micro":
        sum_tp = np.sum(tp)
        sum_fn = np.sum(fn)
        if sum_tp + sum_fn == 0:
            return 0.0
        return sum_tp / (sum_tp + sum_fn)
    elif average == "weighted":
        support = np.sum(cm, axis=1)
        class_recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
        return np.average(class_recall, weights=support)
    else:
        raise ValueError("Undefined average method.")

def f1_score_multiclass(true, pred, average="macro"):
    num_classes = true.shape[1]
    cm = confusion_matrix_multiclass(true, pred)
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp
    precision = np.divide(
        tp, tp + fp,
        out=np.zeros_like(tp, dtype=float),
        where=(tp + fp) != 0
        )
    recall = np.divide(
        tp, tp + fn,
        out=np.zeros_like(tp, dtype=float),
        where=(tp + fn) != 0
        )
    class_f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision, dtype=float),
        where=(precision + recall) != 0)
    if average == "macro":
        return np.mean(class_f1)
    elif average == "micro":
        sum_tp = np.sum(tp)
        sum_fp = np.sum(fp)
        sum_fn = np.sum(fn)
        denominator = 2 * sum_tp + sum_fp + sum_fn
        if denominator == 0:
            return 0.0
        return 2 * sum_tp / denominator
    elif average == "weighted":
        support = np.sum(cm, axis=1)
        if np.sum(support) == 0:
            return 0.0
        return np.average(class_f1, weights=support)
    else:
        raise ValueError("Undefined average method.")