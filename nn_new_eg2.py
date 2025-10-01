from nn_new import NeuralNetwork, NeuralNetworkModel
import numpy as np
import pandas as pd

model = NeuralNetworkModel.load('nn_model_iris_0.01_50000.txt')

nn = NeuralNetwork(model.nn_structure)
df = pd.read_csv('flowers_for_nn.csv')
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
# Features: all columns except last
X = df.iloc[:, :-1].to_numpy()
# Labels: only last column
Y = df.iloc[:, -1].to_numpy()
Y = np.eye(3)[Y]

nn.fit(X,Y,0.01,50000,model.parameterMatrices)

input_features = np.array([6.5,2.8,4.6,1.5])
flower = model.predict(input_features)

print(flower)