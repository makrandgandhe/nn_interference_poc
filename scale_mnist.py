from sklearn.datasets import fetch_openml
import numpy as np

def load_mnist_sklearn(flatten: bool = False):
    """
    Loads the MNIST dataset using sklearn's fetch_openml.
    Returns:
        X: numpy array of shape (n_samples, 28, 28) or (n_samples, 784) if flatten=True
        y: numpy array of labels (as integers)
    """
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(np.int64)
    if not flatten:
        X = X.reshape(-1, 28, 28)
    return X, y


def expand(y):
    new_y = []
    for num in y:
        ny = [0,0,0,0,0,0,0,0,0,0]
        ny[num] = 1
        new_y.append(ny)
    return np.array(new_y)

if __name__ == "__main__":
    X, y = load_mnist_sklearn()
    print("Images shape:", X.shape)
    print(X[0])
    print("Labels shape:", y.shape)
    print(y[0])
    Y = expand(y)
    print("Labels shape:", Y.shape)
    print(Y[0])