import numpy

def sigmoid(x):
    return 1 / (1 + numpy.exp(-x))

def der_sigmoid(x):
    sig = sigmoid(x)
    return sig * (1 - sig)

def binary_cross_entropy(y_true, y_pred, eps=1e-15):
    # Clip predictions to avoid log(0)
    y_pred = numpy.clip(y_pred, eps, 1 - eps)
    return -numpy.mean(y_true * numpy.log(y_pred) + (1 - y_true) * numpy.log(1 - y_pred))


class NeuralNetwork:
    
    def __init__(self, number_of_hidden_layers, number_of_neurons_in_input_layer, number_of_neurons_in_output_layer, number_of_neurons_in_hidden_layers, activation_functions):        
        self.number_of_hidden_layers = number_of_hidden_layers
        self.number_of_neurons_in_input_layer = number_of_neurons_in_input_layer
        self.number_of_neurons_in_output_layer = number_of_neurons_in_output_layer
        self.number_of_neurons_in_hidden_layers = number_of_neurons_in_hidden_layers
        self.activation_functions = activation_functions
        
    def fit(self, X: numpy.array, Y:numpy.array, learning_rate = 0.0001, epochs = 10000):
        
        theta_matrices = []
        
        y_predicted = []
        
        neurons_in_layer = []
        neurons_in_layer.append(self.number_of_neurons_in_input_layer)
        neurons_in_layer.extend(self.number_of_neurons_in_hidden_layers)
        neurons_in_layer.append(self.number_of_neurons_in_output_layer)
        
        
        # prepare theta matrices
        
        for i in range(self.number_of_hidden_layers + 1):
            rows = neurons_in_layer[i + 1]
            columns = neurons_in_layer[i] + 1
            tm = numpy.random.uniform(0.0,1.0, size = (rows, columns))
            theta_matrices.append(tm)
            
        
        for n in range(epochs):
            temp_theta_matrices = []
            for i in range(self.number_of_hidden_layers + 1):
                rows = neurons_in_layer[i + 1]
                columns = neurons_in_layer[i] + 1
                temp_theta_matrices.append(numpy.full( (rows, columns) , 0.0 ))
                
            
            y_predicted.clear()
            
            for i, example in enumerate(X):
                activation_vectors = []
                product_vectors = []
                delta_vectors = []
                
                # polulate the 1st activation vector with an example
                activation_vector = example.copy()
                activation_vector = numpy.insert(activation_vector, 0, 1.0)
                activation_vectors.append(activation_vector)
                
                # forward pass
                for layer in range(self.number_of_hidden_layers + 1):
                    # print(f"theta {theta_matrices[layer].shape}   activation vector {activation_vectors[layer].shape}")
                    product_vector = theta_matrices[layer] @ activation_vectors[layer]
                    product_vectors.append(product_vector)
                    activation_vector = sigmoid(product_vector)
                    if layer != self.number_of_hidden_layers:
                        activation_vector = numpy.insert(activation_vector, 0, 1.0)
                    activation_vectors.append(activation_vector)
                    
                # backward pass
                y = Y[i]
                y_p = activation_vectors[self.number_of_hidden_layers + 1]
                delta_vector = y_p  - y
                delta_vectors.append(delta_vector)
                temp_theta_matrices[self.number_of_hidden_layers] += numpy.outer(delta_vector, activation_vectors[self.number_of_hidden_layers])
                
                for layer in range(self.number_of_hidden_layers, 0, -1):
                    theta_transposed = theta_matrices[layer].T
                    part1 = theta_transposed @ delta_vectors[0]
                    part1 = numpy.delete(part1, 0)
                    part2 = der_sigmoid(product_vectors[layer - 1])
                    delta_vector = part1 * part2
                    # delta_vectors.append(delta_vector)
                    delta_vectors.insert(0, delta_vector)
                    # print(f"delta {delta_vector.shape}  ,  activation vector {activation_vectors[layer - 1].shape}")
                    temp_theta_matrices[layer - 1] += numpy.outer(delta_vector, activation_vectors[layer - 1])
                y_predicted.append(y_p)
                
            
            # compute cost
            
            cost = 0.0
            for i in range(len(Y)):
                loss = binary_cross_entropy(Y[i], y_predicted[i])
                cost += loss
            cost = cost/len(Y)
            print(f":::: {n} --- Cost = [{cost}]")
            
            
            # update theta matrices
            for i in range(len(theta_matrices)):
                theta_matrices[i] = theta_matrices[i] - (learning_rate * temp_theta_matrices[i])

        model = NeuralNetworkModel(self, theta_matrices)
        return model
                
    def predict(self, X: numpy.ndarray, theta_matrices: list[numpy.ndarray]) -> numpy.ndarray:
        """
        Perform a forward pass for all examples in X using the provided theta_matrices.
        Returns the output layer activations (predictions) as a numpy array.
        """
        predictions = []
        for example in X:
            activation_vector = numpy.insert(example, 0, 1.0)  # Add bias to input
            for layer in range(len(theta_matrices)):
                product_vector = theta_matrices[layer] @ activation_vector
                activation_vector = sigmoid(product_vector)
                if layer != len(theta_matrices) - 1:
                    activation_vector = numpy.insert(activation_vector, 0, 1.0)  # Add bias for hidden layers    
            l = 0
            # for k in range(1 , len(activation_vector), 1):
            #     if activation_vector[k] > activation_vector[l]:
            #         l = k
            # predictions.append(l)
            ll = []
            for k in range(0,len(activation_vector)):
                ll.append(activation_vector[k])
            predictions.append(ll)
        return numpy.array(predictions)


class NeuralNetworkModel:
    def __init__(self, network: NeuralNetwork, parameter_matrices):
        self.network = network
        self.parameter_matrices  = parameter_matrices
        
    def predict(self, X: numpy.ndarray):
        predicted = self.network.predict(X,self.parameter_matrices)
        return predicted
                


        
                    
                
                
                    
            
    
        

    
