import numpy as np

class MSE:
    def forward(self, pred, true):
        return np.mean((pred - true) ** 2)
    def backward(self, pred, true):
        return 2 * (pred - true) / pred.size

class BCE:
    def forward(self, pred, true):
        return -np.mean(true * np.log(pred) + (1-true) * np.log(1-pred))
    def backward(self, pred, true):
        return (-true / pred + (1-true) / (1-pred)) / pred.size

class CCE:
    def __init__(self, epsilon=1e-12):
        self.epsilon = epsilon
    def forward(self, pred, true):
        pred = np.clip(pred, self.epsilon, 1.0)
        return -np.mean(np.sum(true * np.log(pred), axis=1))
    def backward(self, pred, true):
        pred = np.clip(pred, self.epsilon, 1.0)
        return -true / pred / pred.shape[0]