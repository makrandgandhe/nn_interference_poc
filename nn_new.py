import numpy as np
import pandas as pd
import json
from io import StringIO

def sigmoid(x):
    return 1/(1 + np.exp(-x))

def sigmoid_der(x):
    sig = sigmoid(x)
    return sig*(1 - sig)



class NeuralNetworkModel:
    def __init__(this, structure: dict, parameterMatrices: np.array):
        this.nn_structure = structure
        this.parameterMatrices = parameterMatrices
        
    def predict(this, input_features):
        nn = NeuralNetwork(this.nn_structure)
        return nn.predict(this.parameterMatrices, input_features)
        
    def save(this, filename: str):
        with open(filename,'w') as model_file:
            model_file.write("# Neural Network Model\n")
            model_file.write("## Structure\n")
            nn_structure_json = json.dumps(this.nn_structure, indent = 4)
            model_file.write(f"{nn_structure_json}\n")
            model_file.write("## Parameter Matrices\n")
            s = StringIO()
            i = 1
            for matrix in this.parameterMatrices:
                model_file.write(f"## Matrix {i} {matrix.shape[0]}x{matrix.shape[1]}\n")
                s.seek(0)
                s.truncate(0)  # clear previous content
                np.savetxt(s, matrix, delimiter=",", fmt="%s")
                csv_str = s.getvalue()
                i += 1
                model_file.write(f"{csv_str}\n")
                
        
    
    @staticmethod
    def load(filename: str):
        with open(filename, 'r') as model_file:
            lines = model_file.readlines()

        # Parse structure JSON
        structure_lines = []
        param_start = None
        for idx, line in enumerate(lines):
            if line.strip() == "## Parameter Matrices":
                param_start = idx
                break
            if not line.startswith("#"):
                structure_lines.append(line)

        structure = json.loads("".join(structure_lines))

        # Parse parameter matrices
        parameterMatrices = []
        current_matrix = []
        for line in lines[param_start+1:]:
            if line.startswith("## Matrix"):
                if current_matrix:
                    arr = np.loadtxt(current_matrix, delimiter=",")
                    if arr.ndim == 1:  # ensure 2D
                        arr = arr.reshape(1, -1)
                    parameterMatrices.append(arr)
                    current_matrix = []
            elif line.strip():
                current_matrix.append(line)

        # Add the last matrix
        if current_matrix:
            arr = np.loadtxt(current_matrix, delimiter=",")
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            parameterMatrices.append(arr)

        return NeuralNetworkModel(structure, parameterMatrices)
            
        
        


class NeuralNetwork:
    def __init__(this, structure: dict):
        this.numberOfFeatures = structure.get('numberOfFeatures')
        this.numberOfHiddenLayers = structure.get('numberOfHiddenLayers')
        this.numberOfNodesInEachHiddenLayer = structure.get("numberOfNodesInEachHiddenLayer")
        this.numberOfOutputNodes = structure.get('numberOfOutputNodes')
        
    def fit(this, X: np.array , Y: np.array, learning_rate: int, epochs: int, existing_theta_matrices = None):
        
        # 1.  Make theta and temp_theta matrices with random numbers
        theta_matrices = []
        number_of_theta_matrices = this.numberOfHiddenLayers + 1
        number_of_nodes = [this.numberOfFeatures+1] + [k+1 for k in this.numberOfNodesInEachHiddenLayer] + [this.numberOfOutputNodes]
        if existing_theta_matrices is not None:
            theta_matrices = existing_theta_matrices
        else:
            for i in range(number_of_theta_matrices):
                if i != number_of_theta_matrices -1: theta = np.random.rand(number_of_nodes[i+1] - 1, number_of_nodes[i])
                else: theta = np.random.rand(number_of_nodes[i+1], number_of_nodes[i])
                theta_matrices.append(theta)
            
            
        # 2.  Add a column of 1 (bias term)
        X = np.hstack([np.ones((X.shape[0], 1)), X])
        m = X.shape[0]
        # 3.  Loop 1 start on epochs
        prev_cost = None
        for n in range(1, epochs+1):
            
            # 4.  Loop 2 start on X examples
            temp_theta_matrices = []
            for l in range(number_of_theta_matrices):
                temp_theta_matrices.append(np.full(theta_matrices[l].shape, 0.0))
            y_predicted = []
            for i in range(m):
                a = []
                z = []
                # 5.  Get one example out in a[0]
                a.append(X[i])
                # # forward pass        
                # 6.  Loop 3 on input and hidden layers
                # 7.  z[i] = theta[0] * a[i]
                # 8.  a[i+1] = sigmoid(a[i])
                for l in range(number_of_theta_matrices):
                    z.append(theta_matrices[l] @ a[l])
                    act = sigmoid(z[l])
                    if l != number_of_theta_matrices - 1: act = np.insert(act, 0, 1.0)
                    a.append(act)
                y_predicted.append(a[-1])
                # backward pass
                # 10. delta[-1] = y - y_predicted
                # 11. Loop 4 for all hidden layers in reverse
                # 12. delta[-1] = ( delta[-1] @ theta[l].T ) * sigmoid_der(z[l])        
                delta = []
                delta.append(a[-1] - Y[i])
                for l in range(number_of_theta_matrices - 1, 0, -1):
                    d = delta[0] @ theta_matrices[l]
                    d = d[1:]
                    d = d * sigmoid_der(z[l-1])
                    delta.insert(0,d)
                for l in range(number_of_theta_matrices):
                    tmp = np.outer(delta[l],a[l])
                    temp_theta_matrices[l] = temp_theta_matrices[l] + tmp
                    
                
                    
            for l in range(number_of_theta_matrices):
                temp_theta_matrices[l] = (1/m) * temp_theta_matrices[l]
                theta_matrices[l] = theta_matrices[l] - (learning_rate * temp_theta_matrices[l])
            
            y_predicted = np.array(y_predicted)
            cost = - np.sum(Y * np.log(y_predicted + 1e-9)) / m
            
            cost = -np.sum( \
                Y * np.log(y_predicted + 1e-9) + \
                (1 - Y) * np.log(1 - y_predicted + 1e-9) \
                          ) / (m * Y.shape[1])
            
            print(f"{n} ==> {cost}")
            if prev_cost is not None and cost > prev_cost + 1e-2:
                break
            prev_cost = cost
        
        model = NeuralNetworkModel({
        'numberOfFeatures' : this.numberOfFeatures,
        'numberOfHiddenLayers' : this.numberOfHiddenLayers,
        'numberOfNodesInEachHiddenLayer' : this.numberOfNodesInEachHiddenLayer,
        'numberOfOutputNodes': this.numberOfOutputNodes
        }, theta_matrices)
        model.save(f"nn_model_iris_{learning_rate}_{epochs}.txt")
        

            
            


        
        # # Calculate loss
        # 9.  loss = (-ylog(y_predicted) - (1-y)log(1-y_predicted)) / k -> where k is number of output nodes
        # 13. temp_theta += ( a[l] * delta ) / m
        # # Update theta
        # 14. theta = theta - learning_rate * temp_theta
        pass
    
    def predict(this, theta_matrices, input_features):
        a = []
        z = []
        number_of_theta_matrices = len(theta_matrices)
        a.append(input_features)
        a[0] = np.insert(a[0],0,1)
        for l in range(number_of_theta_matrices):
            z.append(theta_matrices[l] @ a[l])
            act = sigmoid(z[l])
            if l != number_of_theta_matrices - 1: act = np.insert(act, 0, 1.0)
            a.append(act)
        predicted_y = a[-1]
        predicted_y = np.argmax(predicted_y)
        return predicted_y
        
    
    def print_structure(this):
        print('Neural Network')
        print(f'Number Of Features = {this.numberOfFeatures}')
        print(f'Number Of Hidden Layers = {this.numberOfHiddenLayers}')
        print(f'Number Of Nodes in each Hidden Layer = {this.numberOfNodesInEachHiddenLayer}')
        print(f'Number Of Output Nodes = {this.numberOfOutputNodes}')
    
if __name__ == '__main__':
    nn = NeuralNetwork({
        'numberOfFeatures' : 4,
        'numberOfHiddenLayers' : 2,
        'numberOfNodesInEachHiddenLayer' : [5, 7],
        'numberOfOutputNodes': 3
    })
    
    df = pd.read_csv('flowers_for_nn.csv')
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    # Features: all columns except last
    X = df.iloc[:, :-1].to_numpy()
    # Labels: only last column
    Y = df.iloc[:, -1].to_numpy()
    Y = np.eye(3)[Y]

    nn.print_structure()
    nn.fit(X, Y, 0.1, 15000)
    