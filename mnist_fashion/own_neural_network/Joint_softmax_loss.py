import numpy as np
from Activation_Softmax import Activation_Softmax
from Loss_Categorical_Cross_Entropy import Loss_Categorical_Cross_Entropy

class Activation_Softmax_Loss_Categorical_Crossentropy:
    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss = Loss_Categorical_Cross_Entropy()

    def forward(self, inputs, y_true):
        self.activation.forward(inputs)
        self.output = self.activation.output
        return self.loss.calculate(self.output, y_true)

    def backward(self, dvalues, y_true):
        samples_number = len(dvalues)

        self.dinputs = dvalues.copy()
        self.dinputs[range(samples_number), y_true] -= 1
        self.dinputs = self.dinputs / samples_number