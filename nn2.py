import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def der_sigmoid(x):
    sig = sigmoid(x)
    return sig * (1 - sig)

def binary_cross_entropy(y_true, y_pred, eps=1e-15):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    loss_matrix = -(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return np.mean(loss_matrix)   # divide by m * k



class NeuralNetwork:
    def __init__(self, number_of_hidden_layers, number_of_neurons_in_input_layer, number_of_neurons_in_output_layer, number_of_neurons_in_hidden_layers, activation_functions):        
        self.number_of_hidden_layers = number_of_hidden_layers
        self.number_of_neurons_in_input_layer = number_of_neurons_in_input_layer
        self.number_of_neurons_in_output_layer = number_of_neurons_in_output_layer
        self.number_of_neurons_in_hidden_layers = number_of_neurons_in_hidden_layers
        self.activation_functions = activation_functions
        
    def fit(self, X: np.ndarray, Y: np.ndarray, learning_rate=0.0001, epochs=10000):
        m = X.shape[0]

        # Build layer structure
        neurons_in_layer = [self.number_of_neurons_in_input_layer] + \
                           self.number_of_neurons_in_hidden_layers + \
                           [self.number_of_neurons_in_output_layer]

        # Initialize weights
        theta_matrices = [
            np.random.uniform(0.0, 1.0, size=(neurons_in_layer[i+1], neurons_in_layer[i] + 1))
            for i in range(self.number_of_hidden_layers + 1)
        ]

        for n in range(epochs):
            # -------- Forward pass --------
            A = np.insert(X, 0, 1.0, axis=1)  # add bias to input
            activations = [A]
            Zs = []

            for i in range(len(theta_matrices)):
                Z = A @ theta_matrices[i].T
                Zs.append(Z)
                A = sigmoid(Z)
                if i != len(theta_matrices) - 1:  # add bias for hidden layers
                    A = np.insert(A, 0, 1.0, axis=1)
                activations.append(A)

            # Final predictions
            Y_pred = activations[-1]

            # -------- Compute loss --------
            cost = binary_cross_entropy(Y, Y_pred)
            
            print(f"Epoch {n}, Cost: {cost:.6f}")

            # -------- Backward pass --------
            deltas = [Y_pred - Y]  # output layer error

            # hidden layers backprop
            for i in range(len(theta_matrices) - 1, 0, -1):
                delta = (deltas[0] @ theta_matrices[i])[:, 1:] * der_sigmoid(Zs[i-1])
                deltas.insert(0, delta)

            # -------- Gradients and weight update --------
            grads = []
            for i in range(len(theta_matrices)):
                grad = (deltas[i].T @ activations[i]) / m
                grads.append(grad)

            for i in range(len(theta_matrices)):
                theta_matrices[i] -= learning_rate * grads[i]

        return NeuralNetworkModel(self, theta_matrices)

    def predict(self, X: np.ndarray, theta_matrices: list[np.ndarray]) -> np.ndarray:
        print("==============PREDICTION=========")
        print(f"X [{X.shape}]")
        print("============================")
        print(X)
        print("============================")
        A = np.insert(X, 0, 1.0, axis=1)
        print(f"A [{A.shape}]")
        print("============================")
        print(A)
        print("============================")
        for i in range(len(theta_matrices)):
            Z = A @ theta_matrices[i].T
            A = sigmoid(Z)
            if i != len(theta_matrices) - 1:
                A = np.insert(A, 0, 1.0, axis=1)
        predictions = np.argmax(A, axis=1)
        ppp = [(predictions[q], A[q]) for q in range(len(A))]
        return (ppp)
    
    def print_structure(self):
        # 5 vibrant contrasting ANSI colors
        COLORS = [
            "\033[91m",  # Red
            "\033[92m",  # Green
            "\033[94m",  # Blue
            "\033[95m",  # Magenta
            "\033[93m",  # Yellow
        ]
        CYAN = "\033[96m"
        RESET = "\033[0m"
        BOLD = "\033[1m"

        # Collect layer sizes
        layers = [self.number_of_neurons_in_input_layer] \
                 + self.number_of_neurons_in_hidden_layers \
                 + [self.number_of_neurons_in_output_layer]

        layer_names = ["Input"] + [f"Hidden {i+1}" for i in range(self.number_of_hidden_layers)] + ["Output"]

        print(f"{BOLD}{CYAN}Neural Network Structure (Horizontal View with Neon Circles){RESET}\n")

        # Function to draw a circle with number inside
        def draw_circle(text, color):
            text = str(text)
            pad = max(3, len(text) + 2)
            top = f"   {color}◜" + "─" * pad + f"◝{RESET}   "
            mid = f"  {color}│{RESET} " + text.center(pad) + f" {color}│{RESET}  "
            bot = f"   {color}◟" + "─" * pad + f"◞{RESET}   "
            return [top, mid, bot]

        # Build multi-line blocks
        circle_blocks = []
        for i, (neurons, name) in enumerate(zip(layers, layer_names)):
            color = COLORS[i % len(COLORS)]  # cycle through 5 colors
            act_fn = self.activation_functions[i] if i < len(self.activation_functions) else "N/A"
            circle = draw_circle(neurons, color)
            label = f"{color}{name}{RESET}\n({act_fn})"
            circle_blocks.append((circle, label))

        # Stitch horizontally
        lines = [""] * 3
        labels = []
        for idx, (circle, label) in enumerate(circle_blocks):
            for j in range(3):
                lines[j] += circle[j]
                if idx < len(circle_blocks) - 1:
                    if j == 1:
                        lines[j] += f"{CYAN}──▶{RESET}"
                    else:
                        lines[j] += "   "
            labels.append(label.center(len(circle[1])))

        # Print graph
        for l in lines:
            print(l)
        print("".join(lbl.center(len(block[1])) for block, lbl in circle_blocks))


class NeuralNetworkModel:
    def __init__(self, network: NeuralNetwork, parameter_matrices):
        self.network = network
        self.parameter_matrices = parameter_matrices
        
    def predict(self, X: np.ndarray):
        return self.network.predict(X, self.parameter_matrices)
    
    def save(self, file_name: str):
        with open(file_name, "w") as model_file:
            # Save network architecture
            model_file.write("# Neural Network Model\n")
            model_file.write(f"hidden_layers={self.network.number_of_hidden_layers}\n")
            model_file.write(f"input_neurons={self.network.number_of_neurons_in_input_layer}\n")
            model_file.write(f"output_neurons={self.network.number_of_neurons_in_output_layer}\n")
            model_file.write(f"hidden_layer_sizes={','.join(map(str, self.network.number_of_neurons_in_hidden_layers))}\n")
            
            # Save parameter matrices
            model_file.write(f"matrices={len(self.parameter_matrices)}\n")
            for idx, m in enumerate(self.parameter_matrices):
                rows, cols = m.shape
                model_file.write(f"# Matrix {idx} ({rows}x{cols})\n")
                for row in m:
                    row_str = ",".join(f"{num:.6f}" for num in row)
                    model_file.write(row_str + "\n")

    @staticmethod
    def load(file_name: str):
        with open(file_name, "r") as model_file:
            lines = [line.strip() for line in model_file if line.strip()]

        # --- Parse metadata ---
        hidden_layers = int(lines[1].split("=")[1])
        input_neurons = int(lines[2].split("=")[1])
        output_neurons = int(lines[3].split("=")[1])
        hidden_layer_sizes = [int(x) for x in lines[4].split("=")[1].split(",") if x]
        num_matrices = int(lines[5].split("=")[1])

        # --- Parse matrices ---
        matrices = []
        line_idx = 6
        for _ in range(num_matrices):
            # Example: "# Matrix 0 (3x3)"
            header = lines[line_idx]
            dims = header.split("(")[1].split(")")[0]
            rows, cols = map(int, dims.split("x"))
            line_idx += 1

            mat_data = []
            for _ in range(rows):
                row_values = [float(x) for x in lines[line_idx].split(",")]
                mat_data.append(row_values)
                line_idx += 1
            matrices.append(np.array(mat_data))

        # --- Rebuild the NeuralNetwork and model ---
        dummy_network = NeuralNetwork(
            number_of_hidden_layers=hidden_layers,
            number_of_neurons_in_input_layer=input_neurons,
            number_of_neurons_in_output_layer=output_neurons,
            number_of_neurons_in_hidden_layers=hidden_layer_sizes,
            activation_functions=["sigmoid"] * (hidden_layers + 1)  # placeholder
        )
        return NeuralNetworkModel(dummy_network, matrices)
    
    








