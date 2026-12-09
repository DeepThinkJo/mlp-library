import copy
import numpy as np
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

class MLP:

    def __init__(self,
                 layers: list[int],
                 activations: list,
                 loss,
                 seed=None):

        # Validate network architecture
        if not isinstance(layers, (list, tuple)) or len(layers) < 2:
            raise ValueError("MLP must have at least two layers.")

        if any(
            not isinstance(n, (int, np.integer))
            or isinstance(n, (bool, np.bool_))
            or n <= 0
            for n in layers
        ):
            raise ValueError("Number of nodes must be positive.")

        if not isinstance(activations, (list, tuple)):
            raise TypeError("Activations must be a list or tuple.")

        if len(activations) != len(layers) - 1:
            raise ValueError("Number of activations must equal len(layers) - 1.")

        for activation in activations:
            if not callable(getattr(activation, "forward", None)):
                raise TypeError("Each activation must implement forward().")
            if not callable(getattr(activation, "backward", None)):
                raise TypeError("Each activation must implement backward().")

        if not callable(getattr(loss, "forward", None)):
            raise TypeError("Loss must implement forward().")
        if not callable(getattr(loss, "backward", None)):
            raise TypeError("Loss must implement backward().")

        # Network architecture
        self.layers = layers
        self.l = len(layers)

        # Forward propagation
        self.z = [None] * self.l
        self.h = [None] * self.l

        # Model parameters
        self.w = [None] + [np.zeros((layers[i-1], layers[i])) for i in range(1, self.l)]
        self.b = [None] + [np.zeros((1, layers[i])) for i in range(1, self.l)]

        # Gradients with respect to intermediate values
        self.dz = [None] * self.l
        self.dh = [None] * self.l
        
        # Gradients with respect to parameters
        self.dw = [None] * self.l
        self.db = [None] * self.l

        # Activation functions
        self.activations = [None] + activations

        # Loss function
        self.loss = loss

        # Random number generator
        self.rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # Forward propagation
    # --------------------------------------------------

    def forward_step(self, i):
        self.z[i] = self.h[i-1] @ self.w[i] + self.b[i]
        self.h[i] = self.activations[i].forward(self.z[i])
    
    def forward_prop(self, x_minibatch):
        self.h[0] = x_minibatch
        for i in range(1, self.l):
            self.forward_step(i)
        return self.h[self.l-1]

    # --------------------------------------------------
    # Loss
    # --------------------------------------------------

    def compute_loss(self, y_pred, y_true):
        return self.loss.forward(y_pred, y_true)

    # gradient w.r.t the final prediction of the model
    def compute_loss_gradient(self, y_pred, y_true):
        return self.loss.backward(y_pred, y_true)


    # --------------------------------------------------
    # Backpropagation
    # --------------------------------------------------

    def backward_step(self, i):
        self.dz[i] = self.activations[i].backward(self.dh[i])
        self.dw[i] = self.h[i-1].T @ self.dz[i]
        self.db[i] = np.sum(self.dz[i], axis=0, keepdims=True)
        self.dh[i-1] = self.dz[i] @ self.w[i].T

    def backward_prop(self, y_minibatch):
        d_pred = self.compute_loss_gradient(self.h[self.l-1], y_minibatch)
        self.dh[self.l-1] = d_pred
        for i in range(self.l-1, 0, -1):
            self.backward_step(i)


    # --------------------------------------------------
    # Gradient computation
    # --------------------------------------------------

    def compute_gradients(self, x, y):
        pred = self.forward_prop(x)
        loss = self.compute_loss(pred, y)
        self.backward_prop(y)
        return loss

    # --------------------------------------------------
    # Training
    # --------------------------------------------------

    def train_minibatch(self, x_minibatch, y_minibatch, optimizer):
        minibatch_loss = optimizer.update(self, x_minibatch, y_minibatch)
        return minibatch_loss

    def train_epoch(self, x, y, minibatch_size, shuffle, optimizer):
        n_samples = len(x)
        if shuffle:
            indices = self.rng.permutation(n_samples)
            x = x[indices]
            y = y[indices]
        epoch_loss = 0.0
        for start in range(0, n_samples, minibatch_size):
            end = start + minibatch_size
            x_minibatch = x[start:end]
            y_minibatch = y[start:end]
            minibatch_loss = self.train_minibatch(x_minibatch, y_minibatch, optimizer)
            epoch_loss += minibatch_loss * len(x_minibatch)
        epoch_loss /= n_samples
        return epoch_loss

    def train(self, x, y, epochs, minibatch_size, shuffle, optimizer, save_param=False, save_interval=None, verbose=True):
        loss_history = []
        param_history = None
        if save_param:
            param_history = {"epoch": [], "weight": [], "bias": []}
            if save_interval is None:
                save_interval = max(1, epochs // 100)
        if verbose and tqdm is not None:
            pbar = tqdm(range(epochs), desc="Training")
        else:
            pbar = range(epochs)
        for epoch in pbar:
            epoch_loss = self.train_epoch(x, y, minibatch_size, shuffle, optimizer)
            loss_history.append(epoch_loss)
            if verbose and tqdm is not None:
                pbar.set_postfix(loss=f"{epoch_loss:.6f}")
            if save_param and ((epoch + 1) % save_interval == 0 or epoch == epochs - 1):
                param_history["epoch"].append(epoch + 1)
                param_history["weight"].append([w.copy() for w in self.w[1:]])
                param_history["bias"].append([b.copy() for b in self.b[1:]])
        return loss_history, param_history

    # --------------------------------------------------
    # Evaluation
    # --------------------------------------------------

    def evaluate(self, x, y, minibatch_size, metrics=None):
        total_samples = x.shape[0]
        total_loss = 0.0
        predictions = []
        results = {}
        metric_values = {name: [] for name in metrics} if metrics else {}
        for start in range(0, total_samples, minibatch_size):
            end = min(start + minibatch_size, total_samples)
            x_minibatch = x[start:end]
            y_minibatch = y[start:end]
            pred = self.forward_prop(x_minibatch)
            minibatch_loss = self.compute_loss(pred, y_minibatch)
            total_loss += minibatch_loss * len(x_minibatch)
            predictions.append(pred)
            if metrics:
                for name, metric in metrics.items():
                    metric_values[name].append(metric(y_minibatch, pred))
        pred = np.concatenate(predictions, axis=0)
        results = {"loss": total_loss / total_samples}
        if metrics:
            for name, metric in metrics.items():
                results[name] = metric(y, pred)
        return results

    # --------------------------------------------------
    # Weight Initialization
    # --------------------------------------------------

    def weight_init(self, method="he", dist="normal"):
        if method not in ("lecun", "xavier", "he"):
            raise ValueError("Unknown initialization method.")
        if dist not in ("normal", "uniform"):
            raise ValueError("Unknown distribution.")
        for i in range(1, self.l):
            fan_in = self.layers[i-1]
            fan_out = self.layers[i]
            if method == "lecun":
                scale = 1 / fan_in
            elif method == "xavier":
                scale = 2 / (fan_in + fan_out)
            else:
                scale = 2 / fan_in
            if dist == "normal":
                std = np.sqrt(scale)
                self.w[i] = self.rng.normal(0, std, (fan_in, fan_out))
            else:
                bound = np.sqrt(3 * scale)
                self.w[i] = self.rng.uniform(-bound, bound, (fan_in, fan_out))

    # --------------------------------------------------
    # Parameter management
    # --------------------------------------------------

    def get_parameters(self):
        return {
            "weight": [w.copy() for w in self.w[1:]],
            "bias"  : [b.copy() for b in self.b[1:]]
        }

    def set_parameters(self, params):
        weights = params["weight"]
        biases  = params["bias"]
        if len(weights) != self.l - 1:
            raise ValueError("Invalid number of weights.")
        if len(biases) != self.l - 1:
            raise ValueError("Invalid number of biases.")
        for i in range(1, self.l):
            if weights[i-1].shape != self.w[i].shape:
                raise ValueError(f"Invalid weight shape at layer {i}.")
            if biases[i-1].shape != self.b[i].shape:
                raise ValueError(f"Invalid bias shape at layer {i}.")
        for i in range(1, self.l):
            self.w[i] = weights[i-1].copy()
            self.b[i] = biases[i-1].copy()

    # --------------------------------------------------
    # Model copying
    # --------------------------------------------------

    def copy(self):
        copied = MLP(
            layers=self.layers.copy(),
            activations=self.activations[1:].copy(),
            loss=self.loss
        )
        copied.set_parameters(self.get_parameters())
        copied.rng.bit_generator.state = copy.deepcopy(
            self.rng.bit_generator.state
        )
        return copied
