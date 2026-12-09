import numpy as np
import pandas as pd

def train_test_split(
        df: pd.DataFrame,
        x_columns: list[str],
        y_columns: list[str],
        test_size=0.2,
        shuffle=True,
        seed=None
):
    x = df[x_columns]
    y = df[y_columns]
    indices = np.arange(len(df))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
    split_idx = int(len(df) * (1 - test_size))
    split_idx = min(max(split_idx, 1), len(df) - 1)
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]
    x_train = np.asarray(x.iloc[train_idx].copy())
    x_test = np.asarray(x.iloc[test_idx].copy())
    y_train = np.asarray(y.iloc[train_idx].copy())
    y_test = np.asarray(y.iloc[test_idx].copy())
    return x_train, x_test, y_train, y_test


def train_val_test_split(
        df: pd.DataFrame,
        x_columns: list[str],
        y_columns: list[str],
        val_size=0.15,
        test_size=0.15,
        shuffle=True,
        seed=None
):
    if (not 0 < val_size < 1) or (not 0 < test_size < 1):
        raise ValueError("val_size and test_size must be between 0 and 1.")
    if val_size + test_size >= 1:
        raise ValueError("val_size + test_size must be less than 1.")
    x = df[x_columns]
    y = df[y_columns]
    n = len(df)
    indices = np.arange(n)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
    val_samples = int(n * val_size)
    test_samples = int(n * test_size)
    train_samples = n - (val_samples + test_samples)
    train_idx = indices[:train_samples]
    val_idx = indices[train_samples:train_samples+val_samples]
    test_idx = indices[train_samples+val_samples:]
    x_train = np.asarray(x.iloc[train_idx].copy())
    x_val = np.asarray(x.iloc[val_idx].copy())
    x_test = np.asarray(x.iloc[test_idx].copy())
    y_train = np.asarray(y.iloc[train_idx].copy())
    y_val = np.asarray(y.iloc[val_idx].copy())
    y_test = np.asarray(y.iloc[test_idx].copy())
    return x_train, x_val, x_test, y_train, y_val, y_test

def one_hot_encode(
        y: np.ndarray,
        classes
):
    if classes is None:
        classes = np.unique(y)
    else:
        classes = np.asarray(classes)
    class_to_index = {
        label: index for index, label in enumerate(classes)
    }
    indices = np.array([class_to_index[label] for label in y[:, 0]])
    return np.eye(len(classes))[indices]