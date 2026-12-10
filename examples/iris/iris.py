from pathlib import Path
import numpy as np
import pandas as pd
from jomlp import *
from jomlp.data import train_test_split, one_hot_encode
from jomlp.visualization import plot_loss

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "Iris.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load dataset
# --------------------------------------------------

iris_df = pd.read_csv(DATA_PATH)

FEATURE_COLUMNS = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]

TARGET_COLUMNS = ["Species"]

x_train, x_test, y_train, y_test = train_test_split(
    iris_df,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
)

CLASSES = np.unique(iris_df["Species"].to_numpy())

y_train = one_hot_encode(y_train, CLASSES)
y_test = one_hot_encode(y_test, CLASSES)

# --------------------------------------------------
# Set hyperparameters
# --------------------------------------------------

LAYERS = [4, 8, 3]
ACTIVATIONS = [ReLU(), Softmax()]
LOSS = CCE()

INIT_METHOD = "xavier"
INIT_DISTRIBUTION = "normal"

EPOCHS = 10000
MINIBATCH_SIZE = len(x_train)
SHUFFLE = True

LEARNING_RATE = 0.001
OPTIMIZER = Adam(alpha=LEARNING_RATE)

SEED = 42

# --------------------------------------------------
# Initialize model
# --------------------------------------------------

iris_mlp = MLP(
    LAYERS,
    ACTIVATIONS,
    LOSS,
    SEED
)
iris_mlp.weight_init(INIT_METHOD, INIT_DISTRIBUTION)

# --------------------------------------------------
# Train model
# --------------------------------------------------

iris_loss_history, _ = iris_mlp.train(
    x_train, y_train,
    EPOCHS,
    MINIBATCH_SIZE,
    SHUFFLE,
    OPTIMIZER,
    False,
    None,
    True
)

# --------------------------------------------------
# Evaluate model
# --------------------------------------------------

results = {
    "accuracy": accuracy_multiclass,
    "precision": precision_multiclass,
    "recall": recall_multiclass,
    "f1-score": f1_score_multiclass,
}

train_result = iris_mlp.evaluate(
    x_test, y_test,
    MINIBATCH_SIZE,
    results
)

print("TRAINING RESULTS")
print("-" * 60)
for name, value in train_result.items():
    print(f"{name:12s}: {value:.6f}")

# --------------------------------------------------
# Plot loss history
# --------------------------------------------------

fig = plot_loss(iris_loss_history)
fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=300)