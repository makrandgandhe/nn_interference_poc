from nn_new import NeuralNetwork, NeuralNetworkModel
import numpy as np
import pandas as pd

df = pd.read_csv('point_in_circle_classification.csv')
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
# Features: all columns except last
X = df.iloc[:, :-1].to_numpy()
# Labels: only last column
Y = df.iloc[:, -1].to_numpy()
Y = np.eye(2)[Y]


nn = NeuralNetwork({
    'numberOfFeatures' : 2,
    'numberOfHiddenLayers' : 2,
    'numberOfNodesInEachHiddenLayer' : [5, 7],
    'numberOfOutputNodes': 2
})
model = nn.fit(X,Y,0.01,50000)

# input_features = np.array([6.5,2.8,4.6,1.5])
# flower = model.predict(input_features)

# print(flower)