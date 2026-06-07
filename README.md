# Linear Regression From Scratch in Python

A production-grade, dependency-free implementation of **Multiple Linear Regression** built from the ground up using core mathematics and **NumPy**. This project bypasses high-level frameworks like `scikit-learn` to showcase the foundational mechanics of optimization via **Gradient Descent**.

## Features

- **Multiple Linearity**: Handles an arbitrary number of independent input features.
- **Vectorized Gradient Descent**: Optimized parameter updates using matrix math instead of slow loops.
- **Scikit-like API**: Familiar `.fit()` and `.predict()` design pattern for plug-and-play readability.
- **Custom Diagnostics**: Native tracking of Mean Squared Error (MSE) history across iterations.

## Mathematical Foundation

The model optimizes parameters by minimizing the Mean Squared Error (MSE) loss function through gradient descent.

### 1. Hypothesis Function
\[y_{predicted} = X \cdot w + b\]

### 2. Loss Function (MSE)
\[J(w, b) = \frac{1}{2n} \sum_{i=1}^{n} (y_{predicted}^{(i)} - y^{(i)})^2\]

### 3. Gradient Formulas
\[\frac{\partial J}{\partial w} = \frac{1}{n} X^T (y_{predicted} - y)\]
\[\frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (y_{predicted}^{(i)} - y^{(i)})\]

---

## Getting Started

### Prerequisites

You only need standard math and matrix arrays to run this project:
- Python 3.8+
- NumPy

### Installation

Clone the repository and install the minimal dependencies:

```bash
git clone https://github.com
cd RegreessionFromScratch
pip install -r requirements.txt
```

---

## Core Implementation

The entire math backbone is packaged inside the standard `LinearRegression` class shown below:

```python
import numpy as np

class LinearRegression:
    def __init__(self, learning_rate=0.001, n_iters=1000):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.loss_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        
        # Initialize weights and bias to zeros
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # Gradient descent optimization
        for _ in range(self.n_iters):
            y_predicted = np.dot(X, self.weights) + self.bias
            
            # Compute tracking loss
            loss = (1 / (2 * n_samples)) * np.sum((y_predicted - y) ** 2)
            self.loss_history.append(loss)

            # Calculate mathematical gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_predicted - y))
            db = (1 / n_samples) * np.sum(y_predicted - y)

            # Update parameters simultaneously
            self.weights += self.lr * dw
            self.bias += self.lr * db

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias
```

---

## Usage Example

Save the engine script and run your evaluation against synthetic or tabular data:

```python
from linear_regression import LinearRegression
import numpy as np

# Generate sample synthetic data
X = np.array([[1, 2], [2, 4], [3, 6], [4, 8]])
y = np.array([3, 5, 7, 9])

# Instantiate and fit the model
model = LinearRegression(learning_rate=0.01, n_iters=500)
model.fit(X, y)

# Make predictions on new observations
X_test = np.array([[5, 10]])
predictions = model.predict(X_test)

print(f"Predicted Weights: {model.weights}")
print(f"Predicted Bias: {model.bias}")
print(f"Prediction for [5, 10]: {predictions}")
```

---

## Project Structure

```text
├── README.md
├── salary.csv
├── RegressionFromScratch.py      # Contains the class implementation
```
