import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

from tqdm import tqdm
from jomlp import *
from jomlp.torch_converter import to_torch, copy_to_torch

from benchmarks import config


# ========================================
# PATHS
# ========================================

ROOT_DIR = Path(__file__).resolve().parents[1]

TRAIN_PATH = ROOT_DIR / config.TRAIN_DATA_PATH
TEST_PATH = ROOT_DIR / config.TEST_DATA_PATH

RESULT_DIR = ROOT_DIR / config.RESULT_DIR
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# Timestamp (local time) is appended to the end of each file name,
# e.g. fixed_epochs_20261211_004500.csv
#      fixed_epochs_summary_20261211_004500.csv
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

_result_file = Path(config.RESULT_FILE)

RESULT_PATH = RESULT_DIR / (
    f"{_result_file.stem}_{TIMESTAMP}{_result_file.suffix}"
)
SUMMARY_PATH = RESULT_DIR / (
    f"{_result_file.stem}_summary_{TIMESTAMP}{_result_file.suffix}"
)


# ========================================
# DEVICE CONFIGURATION
# ========================================

DEVICES = ["cpu"]

if torch.backends.mps.is_available():
    DEVICES.append("mps")

BACKENDS = ["jomlp", *DEVICES]

print("Available devices:", DEVICES)


def synchronize(device):

    if device == "mps":
        torch.mps.synchronize()


# ========================================
# DATASET
# ========================================

def load_mnist(path):

    data = pd.read_csv(path).to_numpy()

    x = data[:, 1:].astype(np.float32) / 255.0

    labels = data[:, 0].astype(np.int64)
    y = np.eye(10, dtype=np.float32)[labels]

    return x, y, labels


print("\nLoading MNIST dataset...")

start_time = time.perf_counter()

train_x, train_y, train_labels = load_mnist(TRAIN_PATH)
test_x, test_y, test_labels = load_mnist(TEST_PATH)

data_loading_time = time.perf_counter() - start_time

print(f"Data loading: {data_loading_time:.2f}s")


# ========================================
# DATA PREPARATION
# ========================================

torch_data = {}
data_preparation_times = {}

for device in DEVICES:

    synchronize(device)

    start_time = time.perf_counter()

    torch_data[device] = (
        torch.tensor(train_x, dtype=torch.float32, device=device),
        torch.tensor(train_labels, dtype=torch.long, device=device),
        torch.tensor(test_x, dtype=torch.float32, device=device),
        torch.tensor(test_labels, dtype=torch.long, device=device)
    )

    synchronize(device)

    data_preparation_times[device] = (
        time.perf_counter() - start_time
    )

    print(
        f"{device.upper()} data preparation: "
        f"{data_preparation_times[device]:.4f}s"
    )


# ========================================
# MODEL FACTORY
# ========================================

def create_jomlp(seed):

    model = MLP(
        config.LAYERS,
        config.ACTIVATIONS,
        CCE(),
        seed
    )

    model.weight_init(
        config.INIT_METHOD,
        config.INIT_DISTRIBUTION
    )

    return model


def create_models(seed):

    # Create the reference JoMLP model
    jomlp_model = create_jomlp(seed)

    # Create PyTorch models from identical initial weights
    torch_models = {}
    torch_optimizers = {}

    for device in DEVICES:

        model = to_torch(jomlp_model)
        copy_to_torch(jomlp_model, model)

        model = model.to(device)

        torch_models[device] = model

        torch_optimizers[device] = optim.Adam(
            model.parameters(),
            lr=config.LEARNING_RATE
        )

    return (
        jomlp_model,
        Adam(),
        torch_models,
        torch_optimizers
    )


# ========================================
# TRAINING FUNCTIONS
# ========================================

criterion = nn.NLLLoss()


def train_torch(
    model,
    optimizer,
    device,
    x,
    y,
    indices,
    batch_size
):

    model.train()

    # Accumulate on the device; synchronize only once per epoch
    epoch_loss = torch.zeros((), device=device)

    indices = torch.as_tensor(
        indices,
        dtype=torch.long,
        device=device
    )

    for start in range(0, len(indices), batch_size):

        batch_indices = indices[start:start + batch_size]

        batch_x = x[batch_indices]
        batch_y = y[batch_indices]

        optimizer.zero_grad()

        pred = model(batch_x)

        loss = criterion(
            torch.log(pred.clamp_min(1e-12)),
            batch_y
        )

        loss.backward()
        optimizer.step()

        epoch_loss += loss.detach() * len(batch_indices)

    return epoch_loss.item() / len(indices)


def evaluate_torch(model, x, y):

    model.eval()

    with torch.no_grad():

        pred = model(x)

        loss = criterion(
            torch.log(pred.clamp_min(1e-12)),
            y
        ).item()

        accuracy = (
            pred.argmax(dim=1) == y
        ).float().mean().item()

    return {
        "loss": loss,
        "accuracy": accuracy
    }


# ========================================
# EXPERIMENT
# ========================================

def run_experiment(
    epochs,
    batch_size,
    repeat
):

    seed = config.SEED + repeat

    # ------------------------------------
    # Model initialization
    # ------------------------------------

    (
        jomlp_model,
        jomlp_optimizer,
        torch_models,
        torch_optimizers
    ) = create_models(seed)

    # ------------------------------------
    # Generate identical data order
    # ------------------------------------

    rng = np.random.default_rng(seed)

    epoch_indices = [
        rng.permutation(len(train_x))
        for _ in range(epochs)
    ]

    results = []

    updates = epochs * int(
        np.ceil(len(train_x) / batch_size)
    )

    samples_processed = epochs * len(train_x)

    # ------------------------------------
    # Train JoMLP
    # ------------------------------------

    jomlp_losses = []

    start_time = time.perf_counter()

    for indices in epoch_indices:

        loss = jomlp_model.train_epoch(
            train_x[indices],
            train_y[indices],
            batch_size,
            False,
            jomlp_optimizer
        )

        jomlp_losses.append(loss)

    jomlp_time = time.perf_counter() - start_time

    # ------------------------------------
    # Evaluate JoMLP
    # ------------------------------------

    jomlp_eval = jomlp_model.evaluate(
        test_x,
        test_y,
        batch_size,
        {"accuracy": accuracy_multiclass}
    )

    results.append({
        "epochs": epochs,
        "batch_size": batch_size,
        "repeat": repeat,
        "seed": seed,
        "device": "jomlp",
        "updates": updates,
        "samples_processed": samples_processed,
        "training_time": jomlp_time,
        "iteration_time": jomlp_time / updates,
        "throughput": samples_processed / jomlp_time,
        "data_preparation_time": 0.0,
        "train_loss": float(jomlp_losses[-1]),
        "test_loss": float(jomlp_eval["loss"]),
        "accuracy": float(jomlp_eval["accuracy"])
    })

    # ------------------------------------
    # Train PyTorch
    # ------------------------------------

    for device in DEVICES:

        model = torch_models[device]
        optimizer = torch_optimizers[device]

        train_tensor_x, train_tensor_y, _, _ = torch_data[device]

        synchronize(device)

        start_time = time.perf_counter()

        losses = []

        for indices in epoch_indices:

            loss = train_torch(
                model,
                optimizer,
                device,
                train_tensor_x,
                train_tensor_y,
                indices,
                batch_size
            )

            losses.append(loss)

        synchronize(device)

        training_time = time.perf_counter() - start_time

        # --------------------------------
        # Evaluation
        # --------------------------------

        _, _, test_tensor_x, test_tensor_y = torch_data[device]

        evaluation = evaluate_torch(
            model,
            test_tensor_x,
            test_tensor_y
        )

        results.append({
            "epochs": epochs,
            "batch_size": batch_size,
            "repeat": repeat,
            "seed": seed,
            "device": device,
            "updates": updates,
            "samples_processed": samples_processed,
            "training_time": training_time,
            "iteration_time": training_time / updates,
            "throughput": samples_processed / training_time,
            "data_preparation_time": data_preparation_times[device],
            "train_loss": float(losses[-1]),
            "test_loss": float(evaluation["loss"]),
            "accuracy": float(evaluation["accuracy"])
        })

    # ------------------------------------
    # Calculate speedup (paired within the same run)
    # ------------------------------------

    cpu_time = next(
        result["training_time"]
        for result in results
        if result["device"] == "cpu"
    )

    jomlp_time = next(
        result["training_time"]
        for result in results
        if result["device"] == "jomlp"
    )

    for result in results:

        result["speedup_vs_cpu"] = (
            cpu_time / result["training_time"]
        )

        result["speedup_vs_jomlp"] = (
            jomlp_time / result["training_time"]
        )

    return results


# ========================================
# BENCHMARK RUNNER
# ========================================

total_experiments = (
    len(config.EPOCHS_LIST)
    * len(config.BATCH_SIZES)
    * config.REPEATS
)

print("\n" + "=" * 60)
print("BENCHMARK CONFIGURATION")
print("=" * 60)

print("Epochs      :", config.EPOCHS_LIST)
print("Batch sizes :", config.BATCH_SIZES)
print("Repeats     :", config.REPEATS)
print("Experiments :", total_experiments)


print("Result file :", RESULT_PATH.name)
print("Summary file:", SUMMARY_PATH.name)


experiment_bar = tqdm(
    total=total_experiments,
    desc="Benchmark",
    dynamic_ncols=True,
    bar_format="{l_bar}{bar:20}{r_bar}"
)

for repeat in range(config.REPEATS):

    for epochs in config.EPOCHS_LIST:

        for batch_size in config.BATCH_SIZES:

            results = run_experiment(
                epochs,
                batch_size,
                repeat
            )

            # Save after every experiment
            result_df = pd.DataFrame(results)

            result_df.to_csv(
                RESULT_PATH,
                mode="a",
                header=not RESULT_PATH.exists(),
                index=False
            )

            experiment_bar.update(1)

experiment_bar.close()


# ========================================
# SUMMARY
# ========================================

SKIP_FIRST_REPEAT = False

df = pd.read_csv(RESULT_PATH)

if SKIP_FIRST_REPEAT and config.REPEATS > 1:
    df = df[df["repeat"] > 0]

df["device"] = pd.Categorical(
    df["device"],
    categories=BACKENDS,
    ordered=True
)

TIMING_METRICS = [
    "training_time",
    "iteration_time",
    "throughput",
    "speedup_vs_cpu",
    "speedup_vs_jomlp"
]

QUALITY_METRICS = [
    "train_loss",
    "test_loss",
    "accuracy"
]

aggregations = {
    metric: ["median", "mean", "std", "min", "max"]
    for metric in TIMING_METRICS
}

aggregations.update({
    metric: ["mean", "std"]
    for metric in QUALITY_METRICS
})

aggregations["repeat"] = ["count"]

summary = (
    df.groupby(
        ["epochs", "batch_size", "device"],
        observed=True
    )
    .agg(aggregations)
)

summary.columns = [
    f"{metric}_{stat}" for metric, stat in summary.columns
]

summary = (
    summary
    .rename(columns={"repeat_count": "n_runs"})
    .reset_index()
    .round(6)
)

HEADLINE_COLUMNS = [
    "epochs",
    "batch_size",
    "device",
    "n_runs",
    "training_time_median",
    "iteration_time_median",
    "throughput_median",
    "speedup_vs_cpu_median",
    "speedup_vs_jomlp_median",
    "accuracy_mean"
]

print("\n" + "=" * 60)
print("BENCHMARK SUMMARY (medians; full statistics in the CSV)")
print("=" * 60)

print(summary[HEADLINE_COLUMNS].to_string(index=False))

summary.to_csv(SUMMARY_PATH, index=False)

print("\nResults saved to:", RESULT_PATH)
print("Summary saved to:", SUMMARY_PATH)
