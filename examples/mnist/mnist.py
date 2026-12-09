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

TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "mnist_train.csv"
TEST_DATA_PATH = PROJECT_ROOT / "data" / "mnist_test.csv"

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load dataset
# --------------------------------------------------

mnist_train_df = pd.read_csv(TRAIN_DATA_PATH)
mnist_test_df = pd.read_csv(TEST_DATA_PATH)

mnist_train_x = mnist_train_df.iloc[:, 1:].to_numpy()
mnist_train_y = mnist_train_df.iloc[:, 0].to_numpy().reshape(-1,1)

mnist_test_x = mnist_test_df.iloc[:, 1:].to_numpy()
mnist_test_y = mnist_test_df.iloc[:, 0].to_numpy().reshape(-1,1)

CLASSES = np.unique(mnist_train_y)

mnist_train_y = one_hot_encode(mnist_train_y, CLASSES)
mnist_test_y = one_hot_encode(mnist_test_y, CLASSES)

# --------------------------------------------------
# Set hyperparameters
# --------------------------------------------------

LAYERS = [784, 128, 10]
ACTIVATIONS = [ReLU(), Softmax()]
LOSS = CCE()

INIT_METHOD = "lecun"
INIT_DISTRIBUTION = "normal"

EPOCHS = 1000
MINIBATCH_SIZE = 64
SHUFFLE = True

LEARNING_RATE = 0.001
OPTIMIZER = Adam(alpha=LEARNING_RATE)

SEED = 42

# --------------------------------------------------
# Initialize model
# --------------------------------------------------

mnist_mlp = MLP(
    LAYERS,
    ACTIVATIONS,
    LOSS,
    SEED
)
mnist_mlp.weight_init(INIT_METHOD, INIT_DISTRIBUTION)

# --------------------------------------------------
# Train model
# --------------------------------------------------

mnist_loss_history, _ = mnist_mlp.train(
    mnist_train_x, mnist_train_y,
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

train_result = mnist_mlp.evaluate(
    mnist_test_x, mnist_test_y,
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

fig = plot_loss(mnist_loss_history)
fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=300)