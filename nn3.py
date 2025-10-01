import numpy as np
from sklearn.datasets import fetch_openml
from typing import List


class SimpleNN:
    def __init__(self, inputs: int, hidden: List[int], outputs: int, learning_rate: float = 0.01) -> None:
        self.learning_rate = learning_rate
        sizes = [inputs] + hidden + [outputs]

        # He initialization for ReLU
        self.weights: List[np.ndarray] = [
            np.random.randn(sizes[i], sizes[i + 1]) * np.sqrt(2.0 / sizes[i])
            for i in range(len(sizes) - 1)
        ]
        self.biases: List[np.ndarray] = [
            np.zeros((1, sizes[i + 1]))
            for i in range(len(sizes) - 1)
        ]

    # activations
    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def _relu_derivative(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(float)

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        return e / np.sum(e, axis=1, keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 50) -> "SimpleNN":
        y_encoded = np.eye(np.max(y) + 1)[y]

        for epoch in range(epochs):
            # forward
            values = [X]
            zs = []
            for i in range(len(self.weights) - 1):
                z = values[-1] @ self.weights[i] + self.biases[i]
                zs.append(z)
                values.append(self._relu(z))
            z_last = values[-1] @ self.weights[-1] + self.biases[-1]
            zs.append(z_last)
            out = self._softmax(z_last)
            values.append(out)

            # compute loss (cross-entropy)
            loss = -np.mean(np.sum(y_encoded * np.log(out + 1e-9), axis=1))

            # backward
            errors = out - y_encoded
            grads_w = [None] * len(self.weights)
            grads_b = [None] * len(self.biases)

            grads_w[-1] = values[-2].T @ errors / X.shape[0]
            grads_b[-1] = np.mean(errors, axis=0, keepdims=True)

            delta = errors
            for i in reversed(range(len(self.weights) - 1)):
                delta = (delta @ self.weights[i + 1].T) * self._relu_derivative(zs[i])
                grads_w[i] = values[i].T @ delta / X.shape[0]
                grads_b[i] = np.mean(delta, axis=0, keepdims=True)

            # update
            for i in range(len(self.weights)):
                self.weights[i] -= self.learning_rate * grads_w[i]
                self.biases[i] -= self.learning_rate * grads_b[i]

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = X
        for i in range(len(self.weights) - 1):
            out = self._relu(out @ self.weights[i] + self.biases[i])
        out = self._softmax(out @ self.weights[-1] + self.biases[-1])
        return np.argmax(out, axis=1)


def load_mnist(flatten: bool = True):
    """
    Load MNIST dataset from OpenML.
    Returns (X_train, y_train), (X_test, y_test)
    """
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data.astype(np.float32) / 255.0  # normalize
    y = mnist.target.astype(np.int64)

    # 60k train, 10k test
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    if not flatten:
        X_train = X_train.reshape(-1, 28, 28)
        X_test = X_test.reshape(-1, 28, 28)

    return (X_train, y_train), (X_test, y_test)


if __name__ == "__main__":
    # load data
    (X_train, y_train), (X_test, y_test) = load_mnist(flatten=True)

    # use subset for quick test
    X_train_small = X_train[:2000]
    y_train_small = y_train[:2000]
    X_test_small = X_test[:500]
    y_test_small = y_test[:500]

    # build network
    net = SimpleNN(inputs=784, hidden=[128, 64], outputs=10, learning_rate=0.01)

    print("Training...")
    net.fit(X_train_small, y_train_small, epochs=100000)

    print("Testing...")
    preds = net.predict(X_test_small)
    acc = np.mean(preds == y_test_small)
    print(f"Accuracy: {acc:.4f}")
