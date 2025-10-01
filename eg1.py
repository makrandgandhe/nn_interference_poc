from sklearn.datasets import fetch_openml
import numpy as np
from nn2 import NeuralNetwork, NeuralNetworkModel
from datetime import datetime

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

def load_mnist_test(flatten: bool = False):
    """
    Loads the MNIST test set using sklearn's fetch_openml.
    Returns:
        X_test: numpy array of shape (10000, 28, 28) or (10000, 784) if flatten=True
        y_test: numpy array of labels (as integers)
    """
    mnist = fetch_openml('mnist_784', version=1, as_frame=False)
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(np.int64)
    # Standard MNIST split: last 10,000 samples are test set
    X_test = X[-100:]
    y_test = y[-100:]
    if not flatten:
        X_test = X_test.reshape(-1, 28, 28)
    return X_test, y_test

def flatten(X):
    return X.reshape(X.shape[0], -1)
    

def expand(y):
    new_y = []
    for num in y:
        ny = [0,0,0,0,0,0,0,0,0,0]
        ny[num] = 1
        new_y.append(ny)
    return np.array(new_y)

if __name__ == "__main__":
    X, y = load_mnist_sklearn()
    # print("Images shape:", X.shape)
    # print(X[0])
    X = flatten(X)
    # print("Images shape:", X.shape)
    # print(X[0])
    # print("Labels shape:", y.shape)
    # print(y[0])
    Y = expand(y)
    # print("Labels shape:", Y.shape)
    # print(Y[0])
    epochs = 75
    learning_rate = 0.1
    print(f"Learning Rate = {learning_rate}")
    print(f"epochs = {epochs}")
    network = NeuralNetwork(2, 28*28 ,10, [5 , 7], [] )
    network.print_structure()
    
    model = network.fit(X,Y, epochs=epochs, learning_rate=learning_rate)
    
    X, y = load_mnist_test()
    print(f"X [{X.shape}]")
    print("=============================")
    print(X)
    print("=============================")
    X = flatten(X)
    predictions = model.predict(X)
    now = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
    model.save(f"model_{epochs}_{learning_rate}_{now}")    
    comp = list(zip(y,predictions))
    for c in comp:
        print(c)
        
    
