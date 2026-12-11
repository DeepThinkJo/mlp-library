# MLP Library

A Multi-Layer Perceptron (MLP) library implemented from scratch using NumPy.

This project focuses on understanding the mathematical foundations of neural networks through direct implementation of forward propagation, backpropagation, optimization algorithms, and model evaluation.

## Overview

The goal of this project is to build an MLP library from scratch without relying on deep learning frameworks for its core implementation.

The library provides fundamental components for training neural networks, while PyTorch is used separately to validate the numerical correctness of the implementation.

## Features

### 1. Neural Network

- Fully connected Multi-Layer Perceptron (MLP)
- Forward propagation
- Backpropagation using the chain rule
- Mini-batch training
- Configurable network architecture
- Reproducible initialization with random seeds

### 2. Activation Functions

- ReLU
- Sigmoid
- Tanh
- Identity
- Softmax

### 3. Loss Functions

- Mean Squared Error (MSE)
- Binary Cross Entropy (BCE)
- Categorical Cross Entropy (CCE)

### 4. Optimization Algorithms

- Stochastic Gradient Descent (SGD)
- Momentum
- Nesterov Accelerated Gradient (NAG)
- AdaGrad
- RMSProp
- Adam

### 5. Weight Initialization

- LeCun Initialization
- Xavier Initialization
- He Initialization
- Normal and Uniform distributions

### 6. Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score

### 7. Utilities

- Train-test split
- One-hot encoding
- Loss visualization
- Decision boundary visualization for binary classification

## Project Report

A detailed report covering the mathematical foundations,
implementation details, numerical stability, experiments,
and performance benchmarks.

- [Read the Project Report (PDF)](docs/report/report.pdf)
- [LaTeX Source](docs/report/)

## Project Structure

```text
mlp-library/
│
├── jomlp/
│   ├── __init__.py
│   ├── mlp.py
│   ├── activations.py
│   ├── losses.py
│   ├── optimizers.py
│   ├── metrics.py
│   ├── data.py
│   ├── visualization.py
│   └── torch_converter.py
│
├── examples/
│   ├── xor/
│   ├── iris/
│   └── mnist/
│
├── tests/
│
├── benchmarks/
│
├── results/
│
├── data/
│
├── README.md
├── LICENSE
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/DeepThinkJo/mlp-library.git
cd mlp-library
```

Install the required dependencies:

```bash
pip install numpy pandas matplotlib tqdm
```

PyTorch is additionally required for numerical comparison tests and PyTorch conversion utilities.

```bash
pip install torch
```

## Usage

The following example demonstrates how to initialize an MLP.

```python
from jomlp import MLP
from jomlp.activations import ReLU, Softmax
from jomlp.losses import CCE

# Define network architecture
model = MLP(
    layers=[4, 16, 3],
    activations=[ReLU(), Softmax()],
    loss=CCE(),
    seed=42
)
```

The network architecture is specified through the `layers` argument, while activation functions and the loss function are configurable.

For complete training examples, refer to the `examples/` directory.

## Examples

The library is tested on three different learning tasks.

### XOR

A binary classification problem used to examine the learning behavior of a small neural network.

- Nonlinear classification
- Tanh and Sigmoid activation functions
- Binary Cross Entropy

### Iris

A multiclass classification task using the Iris dataset.

- Multiclass classification
- Softmax activation
- Categorical Cross Entropy
- Adam optimizer

### MNIST

A handwritten digit classification task.

- 10-class classification
- Fully connected neural network
- Mini-batch training
- Performance evaluation using classification metrics

**Note:** Dataset files are not included in this repository. Prepare the required datasets in the `data/` directory before running the corresponding examples.

## Numerical Validation with PyTorch

To verify the correctness of the implementation, the library is compared against equivalent PyTorch models.

The comparison tests cover:

- Forward propagation outputs
- Loss values
- Weight gradients
- Bias gradients
- Parameter updates

Numerical comparisons use floating-point tolerances to account for minor differences in computation.

The purpose of these tests is to validate the mathematical correctness of the NumPy implementation against an established deep learning framework.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- PyTorch (validation and conversion)

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.