from nn_new import NeuralNetwork, NeuralNetworkModel
import numpy as np
model = NeuralNetworkModel.load('nn_model_iris_0.1_15000.txt')
input_features = np.array([6.5,2.8,4.6,1.5])
flower = model.predict(input_features)
print(flower)