import numpy as np

class ReLU:
    def forward(self, z):
        self.z = z
        self.h = np.maximum(0, z)
        return self.h
    def backward(self, dh):
        return dh * (self.z > 0)

class Sigmoid:
    def forward(self, z):
        self.h = 1.0 / (1.0 + np.exp(-z))
        return self.h
    def backward(self, dh):
        return dh * self.h * (1 - self.h)

class Tanh:
    def forward(self, z):
        self.h = np.tanh(z)
        return self.h
    def backward(self, dh):
        return dh * (1 - self.h ** 2)

class Identity:
    def forward(self, z):
        return z
    def backward(self, dh):
        return dh

class Softmax:
    def forward(self, z):
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        self.h = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self.h
    def backward(self, dh):
        dot = np.sum(dh * self.h, axis=1, keepdims=True)
        return self.h * (dh - dot)