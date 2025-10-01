import numpy as np
from skimage.transform import resize

def scale_mnist_images(X: np.ndarray, new_shape=(48, 48)) -> np.ndarray:
    """
    Rescale each image in the MNIST dataset to the specified new_shape (default 48x48).
    X: numpy array of shape (n_samples, height, width) or (n_samples, height*width)
    Returns: numpy array of shape (n_samples, 48, 48)
    """
    # If X is flat, reshape to (n_samples, 28, 28)
    if X.ndim == 2 and X.shape[1] == 28*28:
        X = X.reshape(-1, 28, 28)
    scaled_images = np.array([
        resize(img, new_shape, anti_aliasing=True) for img in X
    ])
    return scaled_images
