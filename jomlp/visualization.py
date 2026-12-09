import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def plot_loss(
        loss_history: list,
        title="Loss Curve",
        xlabel="Epoch",
        ylabel="Loss",
        figsize=(8,5)
):
    loss_history = np.asarray(loss_history)
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(
        np.arange(1, len(loss_history) + 1),
        loss_history
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig

# only for binary classification tasks whose number of features equals 2
def plot_decision_boundary(mlp, x, y, params=None, resolution=200, margin=0.5):
    x = np.asarray(x)
    y = np.asarray(y)
    temp_model = mlp.copy()
    if params is not None:
        temp_model.set_parameters(params)
    x_min, x_max = x[:, 0].min() - margin, x[:, 0].max + margin
    y_min, y_max = x[:, 1].min() - margin, x[:, 1].max + margin
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    pred = temp_model.forward_prop(grid)
    pred = (pred >= 0.5).astype(int).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(7,6))
    ax.contourf(
        xx, yy, pred,
        levels=[-0.5,0.5,1.5],
        alpha = 0.3,
        cmap="coolwarm"
    )
    ax.scatter(x[:, 0], x[:, 1],
               c=y.ravel(), cmap="coolwarm", edgecolors="black")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Decision Boundary")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig

def animate_decision_boundary(
    model,
    x,
    y,
    param_history,
    interval=100,
    resolution=200,
    margin=1.0
):
    fig, ax = plt.subplots(figsize=(7, 6))

    temp_model = model.copy()

    epochs = param_history["epoch"]
    weights = param_history["weight"]
    biases = param_history["bias"]

    # Create feature grid once.
    x_min, x_max = x[:, 0].min() - margin, x[:, 0].max() + margin
    y_min, y_max = x[:, 1].min() - margin, x[:, 1].max() + margin

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )

    grid = np.c_[xx.ravel(), yy.ravel()]

    def update(frame):
        ax.clear()

        params = {
            "weight": weights[frame],
            "bias": biases[frame]
        }

        temp_model.set_parameters(params)

        pred = temp_model.forward_prop(grid)
        pred = (pred >= 0.5).astype(int).reshape(xx.shape)

        ax.contourf(
            xx, yy, pred,
            levels=[-0.5, 0.5, 1.5],
            alpha=0.3,
            cmap="coolwarm"
        )

        ax.scatter(
            x[:, 0], x[:, 1],
            c=y.ravel(),
            cmap="coolwarm",
            edgecolors="black"
        )

        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.set_title(f"Decision Boundary - Epoch {epochs[frame]}")
        ax.grid(alpha=0.2)

    ani = FuncAnimation(
        fig,
        update,
        frames=len(epochs),
        interval=interval,
        repeat=False
    )

    fig.tight_layout()

    return ani