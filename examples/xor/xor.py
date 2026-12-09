from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from jomlp import *
from jomlp.visualization import plot_loss, animate_decision_boundary

# --------------------------------------------------
# Paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "xor.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load dataset
# --------------------------------------------------

xor_df = pd.read_csv(DATA_PATH)

xor_x = xor_df.drop(columns=["Id", "y"]).to_numpy()
xor_y = xor_df["y"].to_numpy().reshape((-1, 1))

# --------------------------------------------------
# Set hyperparameters
# --------------------------------------------------

LAYERS = [2, 2, 1]
ACTIVATIONS = [Tanh(), Sigmoid()]
LOSS = BCE()

INIT_METHOD = "xavier"
INIT_DISTRIBUTION = "normal"

EPOCHS = 10000
MINIBATCH_SIZE = 4
SHUFFLE = False

LEARNING_RATE = 0.001
OPTIMIZER = Adam(alpha=LEARNING_RATE)

SAVE_PARAMETERS = True
SAVE_INTERVAL = EPOCHS // 100
SEED = 42

# --------------------------------------------------
# Initialize model
# --------------------------------------------------

xor_mlp = MLP(LAYERS, ACTIVATIONS, LOSS, SEED)
xor_mlp.weight_init(INIT_METHOD, INIT_DISTRIBUTION)

# --------------------------------------------------
# Train model
# --------------------------------------------------

xor_loss_history, xor_param_history = xor_mlp.train(
    xor_x,
    xor_y,
    EPOCHS,
    MINIBATCH_SIZE,
    SHUFFLE,
    OPTIMIZER,
    SAVE_PARAMETERS,
    SAVE_INTERVAL
)

# --------------------------------------------------
# Evaluate model
# --------------------------------------------------

trained_params = xor_mlp.get_parameters()

results = {
    "accuracy": accuracy_binary,
    "precision": precision_binary,
    "recall": recall_binary,
    "f1-score": f1_score_binary
}

train_result = xor_mlp.evaluate(xor_x, xor_y, MINIBATCH_SIZE, results)

print("TRAINING RESULTS")
print("-" * 60)
for name, value in train_result.items():
    print(f"{name:12s}: {value:.6f}")

# --------------------------------------------------
# Plot loss history
# --------------------------------------------------

fig = plot_loss(xor_loss_history)
fig.savefig(OUTPUT_DIR / "loss_curve.png", dpi=300)

# --------------------------------------------------
# Animate decision boundary
# --------------------------------------------------

if SAVE_PARAMETERS:
    ani = animate_decision_boundary(
        xor_mlp, xor_x, xor_y, xor_param_history
    )

    ani.save(OUTPUT_DIR / "decision_boundary.gif", writer="pillow", fps=10)