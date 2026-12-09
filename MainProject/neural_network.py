import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class NeuralNetwork:
    def __init__(self, architecture, load_new=True):
        self.weights = []
        self.biases = []
        if load_new:
            for i in range(len(architecture)):
                if i != 0:
                    weight = np.random.randn(
                        architecture[i], architecture[i - 1]
                    ) / np.sqrt(architecture[i - 1])
                    bias = np.random.randn(architecture[i])

                    self.weights.append(weight)
                    self.biases.append(bias)

    def load_params(self, params):
        self.weights = [w.copy() for w in params[0]]
        self.biases = [b.copy() for b in params[1]]

    def forward(self, inputs):
        out = None
        for i in range(len(self.weights)):
            if i == 0:
                out = np.tanh(self.weights[0] @ inputs + self.biases[0])
            elif i == len(self.weights) - 1:
                out = sigmoid(self.weights[i] @ out + self.biases[i])
            else:
                out = np.tanh(self.weights[i] @ out + self.biases[i])

        return out

    def save(self, filename):
        np.savez(
            filename,
            W1=self.weights[0],
            W2=self.weights[1],
            W3=self.weights[2],
            B1=self.biases[0],
            B2=self.biases[1],
            B3=self.biases[2],
        )

    def load_from_file(self, filename):
        with np.load(filename) as data:
            self.weights = [data["W1"], data["W2"], data["W3"]]
            self.biases = [data["B1"], data["B2"], data["B3"]]
