import json
import os
import time
import datetime
from itertools import product
import matplotlib as plt

import numpy as np

import spider_cw.new as GA
from spider_cw.plot import animate_gait

# Activation functions used by the dense network layers
def identity(x):
    return x

def relu(x):
    return np.maximum(0, x)

def relu_deriv(x):
    return np.where(x > 0, 1.0, 0.0)

def leaky_relu(x):
    return np.maximum(0.01 * x, x)

def leaky_relu_deriv(x):
    return np.where(x > 0, 1.0, 0.01)

def sigmoid(x):
    # Map each value to the open interval (0, 1)
    return 1 / (1 + np.exp(-x))

def sigmoid_deriv(x):
    s = sigmoid(x)
    return s * (1.0 - s)

def tanh(x):
    # Map each value to the open interval (-1, 1)
    return np.tanh(x)

def tanh_deriv(x):
    return 1.0 - np.tanh(x) ** 2

ACTIVATIONS = {
    "identity": identity,
    "relu": relu,
    "relu_deriv": relu_deriv,
    "leaky_relu": leaky_relu,
    "leaky_relu_deriv": leaky_relu_deriv,
    "sigmoid": sigmoid,
    "sigmoid_deriv": sigmoid_deriv,
    "tanh": tanh,
    "tanh_deriv": tanh_deriv
}


class DenseLayer:

    #creates a single layer collection of neurons taking:
        #inputs
        #neurons
        #an activation function
        #and the derivative of that activation function (used in backpropagation)
    #facillitating forward and backward traversal through the nueral net

    def __init__(self, n_inputs, n_neurons, activation, activation_deriv):
        self.weights = np.random.uniform(-0.5, 0.5, size=(n_inputs, n_neurons))
        self.biases = np.zeros((1, n_neurons))
        self.activation = activation
        self.activation_deriv = activation_deriv

    #passes inputs through the layer
    def forward(self, inputs):
        self.inputs = inputs
        self.z = inputs @ self.weights + self.biases
        self.output = self.activation(self.z)
        return self.output

    #backpropagates through the neural network updating the weights and biases accordingly
    def backward(self, d_output, learning_rate):
        dz = d_output * self.activation_deriv(self.z)

        d_weights = self.inputs.T @ dz
        d_biases = np.sum(dz, axis=0, keepdims=True)
        d_inputs = dz @ self.weights.T

        self.weights -= learning_rate * d_weights
        self.biases -= learning_rate * d_biases

        return d_inputs


class SimpleGaitNetwork:

        #creates a neural network of {layer_count} depth

        #facillitating training, forward passing, and backproppagation

    def __init__(self, layers, activation_func, activation_deriv, output_func=identity):
        self.layers = []
        len_layers = len(layers) - 1
        last = len_layers - 1

        # layer_count = 4; range(layer_count) -> 0, 1, 2, 3
        for i in range(len_layers):
            prevSize = layers[i]
            currSize = layers[i + 1]

            if i == last:
                self.layers.append(DenseLayer(prevSize, currSize, output_func, activation_deriv))
            else:
                self.layers.append(DenseLayer(prevSize, currSize, activation_func, activation_deriv))

    def forward(self, inputs):

        #Traverses inputs through all available layers

        for layer in self.layers:
            inputs = layer.forward(inputs)
        return inputs

    def predict(self, input):
        output = self.forward(input)
        return output

    def loss(self, output, truth):
        return np.mean((np.asarray(output) - np.asarray(truth)) ** 2)

    def train(self, x_train, y_train, epochs=3000, learning_rate=0.05, x_test=None, y_test=None):

        #compares y_pred and y-train generating a loss value using MSE
        #calculates the error gradient and adjusts the weights of each layer by calling
        #the neuron function .backward() according to the confidence

        n_samples = len(x_train)
        train_losses = []
        test_losses = []

        for epoch in range(1, epochs + 1):
            y_pred = self.forward(x_train)

            error = y_pred - y_train
            loss = self.loss(y_pred, y_train)
            train_losses.append(loss)

            loss_grad = (2.0 * error) / n_samples
            # Backpropagate in reverse, from the output layer to the input layer
            self.reversed_layers = self.layers[::-1]

            for layer_index in range (len(self.reversed_layers)):
                if layer_index == 0:
                    self.grad = self.reversed_layers[layer_index].backward(loss_grad,learning_rate)
                else:
                    self.grad = self.reversed_layers[layer_index].backward(self.grad,learning_rate)

            if x_test is not None and y_test is not None:
                test_loss = self.loss(self.predict(x_test), y_test)
                test_losses.append(test_loss)

            if epoch % 500 == 0 or epoch == 1:
                print(f"Epoch {epoch:4d}/{epochs} | Loss: {loss:.6f}")

        return train_losses, test_losses

    def save(self, path):
        os.makedirs("models", exist_ok=True)
        out_path = os.path.join("models", path)

        layers = [
            {
                "activation": layer.activation.__name__,
                "activation_deriv": layer.activation_deriv.__name__,
                "weights": layer.weights.tolist(),
                "biases": layer.biases.tolist(),
            }
            for layer in self.layers
        ]

        data = {
            "layers": layers,
        }
        with open(out_path, "w") as f:
            json.dump(data, f, indent=4)

    @classmethod
    def load(cls, path):
        out_path = os.path.join("models", path)

        with open(out_path) as f:
            data = json.load(f)

        net = cls.__new__(cls)
        net.layers = []
        for layer_data in data["layers"]:
            weights = np.array(layer_data["weights"])
            biases = np.array(layer_data["biases"])
            activation = ACTIVATIONS[layer_data["activation"]]
            activation_deriv = ACTIVATIONS[layer_data["activation_deriv"]]

            layer = DenseLayer(weights.shape[0], weights.shape[1], activation, activation_deriv)
            layer.weights = weights
            layer.biases = biases
            net.layers.append(layer)
        return net


# Create sine/cosine phase coordinates for every frame in the gait cycle
def get_cyclic_inputs(n_frames=GA.N_FRAMES):
    angles = 2.0 * np.pi * np.arange(n_frames) / n_frames
    return np.column_stack((np.sin(angles), np.cos(angles)))


def scale_to_unit(gait):
    # Scale each joint angle into the range approximately [-1, 1]
    center = 0.5 * (GA.JOINT_MAX + GA.JOINT_MIN)
    half_range = 0.5 * (GA.JOINT_MAX - GA.JOINT_MIN)
    return (gait - center) / half_range


def scale_to_joints(scaled_gait):
    # Convert normalised network output back to angles within joint limits
    center = 0.5 * (GA.JOINT_MAX + GA.JOINT_MIN)
    half_range = 0.5 * (GA.JOINT_MAX - GA.JOINT_MIN)
    gait = scaled_gait * half_range + center
    return np.clip(gait, GA.JOINT_MIN, GA.JOINT_MAX)

def load_training_data(run_ga: bool = False):
    chromo_path = os.path.join("outputs", "chromosome.json")

    if not os.path.exists(chromo_path):
        run_ga = True

    if run_ga:
        best_chromosome, _ = GA.train_ga()
        target_gait = GA.decode(best_chromosome)
    else:
        with open(chromo_path, "r") as f:
            target_gait = np.array(json.load(f))
    return target_gait


def prepare_data(run_ga: bool = False):
    target_gait = load_training_data(run_ga)
    ga_scores = GA.fitness_breakdown(target_gait)
    x = get_cyclic_inputs(GA.N_FRAMES)
    y = scale_to_unit(target_gait)
    return target_gait, ga_scores, x, (x[0::2], y[0::2]), (x[1::2], y[1::2])

def main():
    from spider_cw.visualization import (
        plot_foot_paths,
        plot_footfall,
        plot_gait,
        plot_joint_trajectories,
        plot_loss,
    )

    np.random.seed(42)
    os.makedirs("gaits", exist_ok=True)

    # Alternate frames provide a held-out validation set that is independent
    # of the frames used to update the network weights
    target_gait, ga_scores, X, (X_train, Y_train), (X_test, Y_test) = prepare_data()

    # The [2, 48, 48, 24] architecture maps sine/cosine phase to 24 joint angles
    nn = SimpleGaitNetwork(layers=[2, 48, 48, 24], activation_func=tanh, activation_deriv=tanh_deriv)
    losses, test_losses = nn.train(X_train, Y_train, epochs=3000, learning_rate=0.05, x_test=X_test, y_test=Y_test)
    nn.save("nn_model.json")

    val_loss = nn.loss(nn.forward(X_test), Y_test)
    print(f"\nValidation Loss: {val_loss:.6f}")

    # Convert predictions to joint-angle units before running the gait fitness checks
    nn_gait = scale_to_joints(nn.forward(X))

    print(f"\nMean abs error: {np.abs(nn_gait - target_gait).mean():.6f} rad")

    nn_scores = GA.fitness_breakdown(nn_gait)

    print("\n--- Fitness Comparison ---")
    for key in ["stepping", "coordination", "lift", "smoothness", "total"]:
        print(
            f"{key.capitalize():14s} | GA: {ga_scores[key]:.4f} | NN: {nn_scores[key]:.4f}"
        )

    # Visualise the predicted gait and compare its joint motion with the GA target
    print("\nGenerating plots and animation...")
    animate_gait(chromosome=nn_gait, title="Neural Network Spider Gait", save="gaits/nn_spider_gait.gif")
    plot_loss(losses, test_losses, "nn_loss.png")
    plot_joint_trajectories(target_gait, nn_gait)
    plot_gait(nn_gait)
    plot_footfall(nn_gait)
    plot_foot_paths(nn_gait)


def benchmark_learning_rate():
    # Compare training and held-out losses across learning rates
    from spider_cw.visualization import plot_learning_rate_benchmark

    _, _, _, (x_train, y_train), (x_test, y_test) = prepare_data()

    loss_list = []
    for lr in [0.005, 0.01, 0.05, 0.1, 0.5]:
        # Reset weights so every learning rate starts from the same initialization
        np.random.seed(42)

        print(f"Training with learning rate: {lr}")
        nn = SimpleGaitNetwork(layers=[2, 48, 48, 24], activation_func=tanh, activation_deriv=tanh_deriv)
        losses, test_losses = nn.train(
            x_train,
            y_train,
            epochs=3000,
            learning_rate=lr,
            x_test=x_test,
            y_test=y_test,
        )
        # Keep both loss histories for comparison and plotting
        loss_list.append({
            "lr": lr,
            "train_loss": losses,
            "test_loss": test_losses,
        })

    # Summarise the final losses for each learning rate
    rows = [
        (
            f"LR: {result['lr']!s}",
            f"{result['train_loss'][-1]:.6f}",
            f"{result['test_loss'][-1]:.6f}",
        )
        for result in loss_list
    ]
    headers = ("Learning rate", "Final train loss", "Test loss")
    column_widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    print("\nLearning rate benchmark results:")
    print(" | ".join(header.ljust(width) for header, width in zip(headers, column_widths)))
    print("-+-".join("-" * width for width in column_widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, column_widths)))

    plot_learning_rate_benchmark(loss_list)


def benchmark_architecture():
    # Evaluate combinations of hidden-layer widths and depths
    from spider_cw.visualization import plot_architecture_benchmark

    _, _, _, (x_train, y_train), _ = prepare_data()

    SIZES = [8, 16, 48, 96]
    DEPTHS = [1, 2]

    hidden_layers = [
        list(hidden) for depth in DEPTHS for hidden in product(SIZES, repeat=depth)
    ]

    loss_list = []
    for layer in hidden_layers:
        # Reset weights so each architecture uses a reproducible initialization
        np.random.seed(42)

        print(f"Training with layers: {[2, *layer, 24]}")
        nn = SimpleGaitNetwork(layers=[2, *layer, 24], activation_func=tanh, activation_deriv=tanh_deriv)
        training_start = time.perf_counter()
        train_loss, test_loss = nn.train(
            x_train,
            y_train,
            epochs=3000,
            learning_rate=0.05,
        )
        training_end = time.perf_counter()
        # Record the architecture, its losses, and elapsed training time
        loss_list.append(
            {
                "hidden_layer": layer,
                "train_loss": train_loss,
                "test_loss": test_loss,
                "training_time": training_end - training_start,
            }
        )

    # Format each architecture and its recorded metrics for the summary table
    rows = [
        (
            f"[2, {' → '.join(map(str, result['hidden_layer']))} → 24]",
            f"{result['train_loss'][-1]:.6f}",
            f"{result['test_loss'][-1]:.6f}",
            f"{result['training_time']:.2f}",
        )
        for result in loss_list
    ]
    headers = ("Architecture", "Final train loss", "Test loss", "Time (s)")
    column_widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    print("\nArchitecture benchmark results:")
    print(" | ".join(header.ljust(width) for header, width in zip(headers, column_widths)))
    print("-+-".join("-" * width for width in column_widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, column_widths)))

    plot_architecture_benchmark(loss_list, SIZES)


def benchmark_activations():
    # Compare activation functions using the same network structure
    _, _, _, (x_train, y_train), (x_test, y_test) = prepare_data()

    activations = [(relu, relu_deriv), (leaky_relu, leaky_relu_deriv), (sigmoid, sigmoid_deriv), (tanh, tanh_deriv)]

    loss_list = []
    for activation_pair in activations:
        # Reset weights so each activation starts from the same initialization
        np.random.seed(42)

        activation, activation_deriv = activation_pair
        print(f"Activation: {activation.__name__}")

        nn = SimpleGaitNetwork(layers=[2, 48, 48, 24], activation_func=activation, activation_deriv=activation_deriv)
        train_losses, test_losses = nn.train(x_train, y_train, epochs=3000, learning_rate=0.05, x_test=x_test, y_test=y_test)
        # Keep both loss histories for comparison
        loss_list.append({
            "activation": activation.__name__,
            "train_loss": train_losses,
            "test_loss": test_losses,
        })

    # Summarise the final losses for each activation function
    # Build one display row per activation, using the final recorded train and test losses
    rows = [
        (
            f"{result['activation']}",
            f"{result['train_loss'][-1]:.6f}",
            f"{result['test_loss'][-1]:.6f}",
        )
        for result in loss_list
    ]
    headers = ("Activation", "Final train loss", "Test loss")
    # Size each column to fit both its heading and its longest value
    column_widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    # Print a consistently aligned summary table
    print("\nActivation benchmark results:")
    print(" | ".join(header.ljust(width) for header, width in zip(headers, column_widths)))
    print("-+-".join("-" * width for width in column_widths))
    for row in rows:
        print(" | ".join(value.ljust(width) for value, width in zip(row, column_widths)))


def plot_all_benchmarks(lr_results, architecture_results, activation_results):
    # Arrange the three benchmark summaries side by side in one figure
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Learning rate comparison
    ax = axes[0]

    # Extract the tested rates and each run's final train/test losses
    learning_rates = [r["lr"] for r in lr_results]
    train_losses = [r["train_loss"][-1] for r in lr_results]
    test_losses = [r["test_loss"][-1] for r in lr_results]

    # Offset the bars so each learning rate shows both loss values
    x = np.arange(len(learning_rates))
    width = 0.35

    ax.bar(x - width / 2, train_losses, width, label="Training loss")
    ax.bar(x + width / 2, test_losses, width, label="Test loss")

    ax.set_xticks(x)
    ax.set_xticklabels(learning_rates)
    ax.set_xlabel("Learning rate")
    ax.set_ylabel("Final loss")
    ax.set_title("Learning Rate Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Architecture comparison
    ax = axes[1]

    # Label each architecture by its hidden-layer sizes and collect final losses
    architectures = [
        " → ".join(map(str, r["hidden_layer"]))
        for r in architecture_results
    ]
    train_losses = [r["train_loss"][-1] for r in architecture_results]
    test_losses = [r["test_loss"][-1] for r in architecture_results]

    # Use one x-axis position for each tested architecture.
    x = np.arange(len(architectures))

    # Plot training and test losses together to compare architectures.
    ax.plot(x, train_losses, marker="o", label="Training loss")
    ax.plot(x, test_losses, marker="s", label="Test loss")

    
    ax.set_xticks(x)
    ax.set_xticklabels(architectures, rotation=60, ha="right")
    ax.set_xlabel("Hidden layer architecture")
    ax.set_ylabel("Final loss")
    ax.set_title("Architecture Comparison")
    ax.legend()
    ax.grid(alpha=0.3)


    ax = axes[2]

    # Collect the final losses for each activation function
    activations = [r["activation"] for r in activation_results]
    train_losses = [r["train_loss"][-1] for r in activation_results]
    test_losses = [r["test_loss"][-1] for r in activation_results]

    # Assign a shared x-axis position to each activation function
    x = np.arange(len(activations))

    # Place train and test bars side by side for each activation
    ax.bar(x - width / 2, train_losses, width, label="Training loss")
    ax.bar(x + width / 2, test_losses, width, label="Test loss")

    ax.set_xticks(x)
    ax.set_xticklabels(activations)
    ax.set_xlabel("Activation function")
    ax.set_ylabel("Final loss")
    ax.set_title("Activation Function Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "SimpleGaitNetwork – Benchmark Comparison",
        fontsize=16,
        fontweight="bold"
    )

    
    plt.tight_layout()
    plt.show()


def main():
    from spider_cw.visualization import (
        plot_foot_paths,
        plot_footfall,
        plot_gait,
        plot_joint_trajectories,
        plot_loss,
    )

    # Fix randomness for repeatable training and ensure the animation folder exists
    np.random.seed(42)
    os.makedirs("gaits", exist_ok=True)

    # Load the target gait, GA scores, and train/test data for the neural network
    target_gait, ga_scores, X, (X_train, Y_train), (X_test, Y_test) = prepare_data()

    # Train the network with tanh activations to predict the target joint values
    nn = SimpleGaitNetwork(layers=[2, 48, 48, 24], activation_func=tanh, activation_deriv=tanh_deriv)
    losses, test_losses = nn.train(X_train, Y_train, epochs=3000, learning_rate=0.05, x_test=X_test, y_test=Y_test)

    # Measure prediction error on held-out data
    val_loss = np.mean((nn.forward(X_test) - Y_test) ** 2)
    print(f"\nValidation Loss: {val_loss:.6f}")

    # Convert network predictions to joint angles and evaluate the resulting gait
    nn_gait = scale_to_joints(nn.forward(X))
    nn_scores = GA.fitness_breakdown(nn_gait)

    # Compare the neural-network gait's fitness components with the GA result
    print("\n--- Fitness Comparison ---")
    for key in ["stepping", "coordination", "lift", "smoothness", "total"]:
        print(
            f"{key.capitalize():14s} | GA: {ga_scores[key]:.4f} | NN: {nn_scores[key]:.4f}"
        )

    # Generate the gait animation and plots, then compare benchmark configurations
    print("\nGenerating plots and animation...")
    animate_gait(chromosome=nn_gait, title="Neural Network Spider Gait", save="gaits/nn_spider_gait.gif")
    plot_loss(losses, test_losses, "nn_loss.png")
    plot_joint_trajectories(target_gait, nn_gait)
    plot_gait(nn_gait)
    plot_footfall(nn_gait)
    plot_foot_paths(nn_gait)
    learning_compare = benchmark_learning_rate()
    archetecture_compare = benchmark_architecture()
    activations_compare = benchmark_activations()
    plot_all_benchmarks(learning_compare,archetecture_compare,activations_compare)


if __name__ == "__main__":
    main()
    # benchmark_learning_rate()
    # benchmark_architecture()
    # benchmark_activations()
