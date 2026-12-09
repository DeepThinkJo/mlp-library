import numpy as np

# alpha: step factor (learning rate)
class SGD:
    def __init__(self, alpha=0.01):
        self.alpha = alpha
    def update(self, mlp, x, y):
        loss = mlp.compute_gradients(x, y)
        for i in range(1, mlp.l):
            mlp.w[i] -= self.alpha * mlp.dw[i]
            mlp.b[i] -= self.alpha * mlp.db[i]
        return loss

# alpha: step factor (learning rate)
# beta : momentum coefficient
class Momentum:
    def __init__(self, alpha=0.01, beta=0.9):
        self.alpha = alpha
        self.beta = beta
        self.w_momentum = None
        self.b_momentum = None
    def _init_state(self, mlp):
        if self.w_momentum is None:
            self.w_momentum = [None] + [np.zeros_like(mlp.w[i]) for i in range(1, mlp.l)]
            self.b_momentum = [None] + [np.zeros_like(mlp.b[i]) for i in range(1, mlp.l)]
    def update(self, mlp, x, y):
        self._init_state(mlp)
        loss = mlp.compute_gradients(x, y)
        for i in range(1, mlp.l):
            self.w_momentum[i] = self.beta * self.w_momentum[i] - self.alpha * mlp.dw[i]
            self.b_momentum[i] = self.beta * self.b_momentum[i] - self.alpha * mlp.db[i]
            mlp.w[i] += self.w_momentum[i]
            mlp.b[i] += self.b_momentum[i]
        return loss

# alpha: step factor (learning rate)
# beta : momentum coefficient
class NAG:
    def __init__(self, alpha=0.01, beta=0.9):
        self.alpha = alpha
        self.beta = beta
        self.w_momentum = None
        self.b_momentum = None
    def _init_state(self, mlp):
        if self.w_momentum is None:
            self.w_momentum = [None] + [np.zeros_like(mlp.w[i]) for i in range(1, mlp.l)]
            self.b_momentum = [None] + [np.zeros_like(mlp.b[i]) for i in range(1, mlp.l)]
    def update(self, mlp, x, y):
        self._init_state(mlp)
        pred = mlp.forward_prop(x)
        loss = mlp.compute_loss(pred, y)
        for i in range(1, mlp.l):
            mlp.w[i] += self.beta * self.w_momentum[i]
            mlp.b[i] += self.beta * self.b_momentum[i]
        mlp.compute_gradients(x, y)
        for i in range(1, mlp.l):
            mlp.w[i] -= self.beta * self.w_momentum[i]
            mlp.b[i] -= self.beta * self.b_momentum[i]
            self.w_momentum[i] = self.beta * self.w_momentum[i] - self.alpha * mlp.dw[i]
            self.b_momentum[i] = self.beta * self.b_momentum[i] - self.alpha * mlp.db[i]
            mlp.w[i] += self.w_momentum[i]
            mlp.b[i] += self.b_momentum[i]
        return loss

# alpha   : step factor
# epsilon : small value to prevent division by zero
# dw_sqsum: squared sum of gradient w.r.t weights
# db_sqsum: squared sum of gradient w.r.t biases
class AdaGrad:
    def __init__(self, alpha=0.01, epsilon=1e-8):
        self.alpha = alpha
        self.epsilon = epsilon
        self.dw_sqsum = None
        self.db_sqsum = None
    def _init_state(self, mlp):
        if self.dw_sqsum is None:
            self.dw_sqsum = [None] + [np.zeros_like(mlp.w[i]) for i in range(1, mlp.l)]
            self.db_sqsum = [None] + [np.zeros_like(mlp.b[i]) for i in range(1, mlp.l)]
    def update(self, mlp, x, y):
        self._init_state(mlp)
        loss = mlp.compute_gradients(x, y)
        for i in range(1, mlp.l):
            self.dw_sqsum[i] += mlp.dw[i] ** 2
            self.db_sqsum[i] += mlp.db[i] ** 2
            mlp.w[i] -= self.alpha / (self.epsilon + np.sqrt(self.dw_sqsum[i])) * mlp.dw[i]
            mlp.b[i] -= self.alpha / (self.epsilon + np.sqrt(self.db_sqsum[i])) * mlp.db[i]
        return loss

# alpha   : step factor
# gamma   : decay rate
# epsilon : small value to prevent division by zero
# dw_sqsum: squared sum of gradient w.r.t weights
# db_sqsum: squared sum of gradient w.r.t biases
class RMSProp:
    def __init__(self, alpha=0.001, gamma=0.9, epsilon=1e-8):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.dw_sqsum = None
        self.db_sqsum = None
    def _init_state(self, mlp):
        if self.dw_sqsum is None:
            self.dw_sqsum = [None] + [np.zeros_like(mlp.w[i]) for i in range(1, mlp.l)]
            self.db_sqsum = [None] + [np.zeros_like(mlp.b[i]) for i in range(1, mlp.l)]
    def update(self, mlp, x, y):
        self._init_state(mlp)
        loss = mlp.compute_gradients(x, y)
        for i in range(1, mlp.l):
            self.dw_sqsum[i] = self.gamma * self.dw_sqsum[i] + (1 - self.gamma) * mlp.dw[i] ** 2
            self.db_sqsum[i] = self.gamma * self.db_sqsum[i] + (1 - self.gamma) * mlp.db[i] ** 2
            mlp.w[i] -= self.alpha / (self.epsilon + np.sqrt(self.dw_sqsum[i])) * mlp.dw[i]
            mlp.b[i] -= self.alpha / (self.epsilon + np.sqrt(self.db_sqsum[i])) * mlp.db[i]
        return loss

# alpha     : step factor
# gamma_v   : decay rate of momentum
# gamma_s   : decay rate of sum of squared gradient
# epsilon   : small value to prevent division by zero
# w_momentum:
# b_momentum:
# dw_sqsum  : squared sum of gradient w.r.t weights
# db_sqsum  : squared sum of gradient w.r.t biases
class Adam:
    def __init__(self, alpha=0.001, gamma_v=0.9, gamma_s=0.999, epsilon=1e-8):
        self.alpha = alpha
        self.gamma_v = gamma_v
        self.gamma_s = gamma_s
        self.epsilon = epsilon
        self.iter = 0
        self.w_momentum = None
        self.b_momentum = None
        self.dw_sqsum = None
        self.db_sqsum = None
    def _init_state(self, mlp):
        if self.w_momentum is None:
            self.w_momentum = [None] + [np.zeros_like(mlp.w[i]) for i in range(1, mlp.l)]
            self.b_momentum = [None] + [np.zeros_like(mlp.b[i]) for i in range(1, mlp.l)]
            self.dw_sqsum = [None] + [np.zeros_like(mlp.w[i]) for i in range(1, mlp.l)]
            self.db_sqsum = [None] + [np.zeros_like(mlp.b[i]) for i in range(1, mlp.l)]
    def update(self, mlp, x, y):
        self._init_state(mlp)
        loss = mlp.compute_gradients(x, y)
        self.iter += 1
        for i in range(1, mlp.l):
            self.w_momentum[i] = self.gamma_v * self.w_momentum[i] + (1 - self.gamma_v) * mlp.dw[i]
            self.b_momentum[i] = self.gamma_v * self.b_momentum[i] + (1 - self.gamma_v) * mlp.db[i]
            self.dw_sqsum[i] = self.gamma_s * self.dw_sqsum[i] + (1 - self.gamma_s) * mlp.dw[i] ** 2
            self.db_sqsum[i] = self.gamma_s * self.db_sqsum[i] + (1 - self.gamma_s) * mlp.db[i] ** 2
            new_w_momentum = self.w_momentum[i] / (1 - self.gamma_v ** self.iter)
            new_b_momentum = self.b_momentum[i] / (1 - self.gamma_v ** self.iter)
            new_dw_sqsum = self.dw_sqsum[i] / (1 - self.gamma_s ** self.iter)
            new_db_sqsum = self.db_sqsum[i] / (1 - self.gamma_s ** self.iter)
            mlp.w[i] -= self.alpha * new_w_momentum / (self.epsilon + np.sqrt(new_dw_sqsum))
            mlp.b[i] -= self.alpha * new_b_momentum / (self.epsilon + np.sqrt(new_db_sqsum))
        return loss