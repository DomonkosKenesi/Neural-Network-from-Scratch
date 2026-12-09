import numpy as np
from Own_Flatten import Own_Flatten
from Loss import Loss
from Loss_Categorical_Cross_Entropy import Loss_Categorical_Cross_Entropy
from Layer_Dense import Layer_Dense
from Activation_ReLU import Activation_ReLU
from Activation_Softmax import Activation_Softmax
from Joint_softmax_loss import Activation_Softmax_Loss_Categorical_Crossentropy
from Optimizer_Adam import Optimizer_Adam
from Params_Save_Load import Parameter_Save_Load
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

from Neural_Network_Rebuilder import Layer_Save_Load


(X_train_valid, y_train_valid), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
print("\n")
print(f"The shape of the train and validation set:\n{X_train_valid.shape}\ndatatype: {X_train_valid.dtype}")
print("\n")
print(f"The shape of the test set:\n{X_test.shape}\ndatatype: {X_test.dtype}")
print("\n")

#The pixel values range from [0, 255] but we need them to be normalized [0, 1]
#NOTE: THERE COULD BE A PROBLEM BECAUSE I SPLIT AT THE FIRST 5000 SAMPLE AND I DONT GRARANTUE THE SAME DISTRIBUTION FOR THE VALIDATION SET AS THE TRAINING DATASET => HAS TO BE FIXED LATER
X_valid, X_train = X_train_valid[:5000] / 255., X_train_valid[5000:] / 255.
y_valid, y_train = y_train_valid[:5000], y_train_valid[5000:]


X_valid = (X_train_valid[:5000] / 255.).astype(np.float32)
X_train = (X_train_valid[5000:] / 255.).astype(np.float32)


X_test = X_test / 255.

print(f"The shape of the validation set only:\n{X_valid.shape}")
print("\n")

print(f"Shape of the valid set classification:\n{y_valid.shape}")

#Give name for the specifications instead of using numbers
class_names = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankel Boot"]

#Show an example of the dataset [first 40 images]
""" 
#First 40 examples from the training set
n_rows = 4
n_columns = 10
plt.figure(figsize = (n_columns * 1.2 , n_rows * 1.2))
for row in range(n_rows):
    for col in range(n_columns):
        index = n_columns * row + col
        plt.subplot(n_rows, n_columns, index + 1)
        plt.imshow(X_train[index], cmap = "binary", interpolation = "nearest")
        plt.axis("off")
        plt.title(class_names[y_train[index]], fontsize = 12)
plt.subplots_adjust(wspace = 0.2, hspace = 0.5)
plt.show()
 """

#Writing my own flatten function to get the inputs from a 28x28 grid to a one dimensional vector with 748 inputs




#Create the layers
flatten = Own_Flatten()
dense1 = Layer_Dense(784, 300)
activation1 = Activation_ReLU()
dense2 = Layer_Dense(300, 100)
activation2 = Activation_ReLU()
dense3 = Layer_Dense(100, 10)
activation_loss = Activation_Softmax_Loss_Categorical_Crossentropy()

optimizer = Optimizer_Adam(learning_rate = 0.02, decay = 5e-7)


for epoch in range(10):
    flatten.forward(X_train)
    dense1.forward(flatten.output)
    activation1.forward(dense1.output)

    dense2.forward(activation1.output)
    activation2.forward(dense2.output)

    dense3.forward(activation2.output)

    data_loss = activation_loss.forward(dense3.output, y_train)

    regularization_loss = (activation_loss.loss.regularization_loss(dense1) + activation_loss.loss.regularization_loss(dense2))

    #combined loss
    loss = data_loss + regularization_loss


    #Accuracy of the model calculations
    predictions = np.argmax(activation_loss.output, axis = 1)
    if len(y_train.shape) == 2:
        y_train = np.argmax(y, axis = 1)
    accuracy = np.mean(predictions == y_train)

    if not epoch % 10:
        print(f"epoch: {epoch}" + 
                f" acc: {accuracy:.3f}" +
                f" loss: {loss:.3f}" + 
                f" lr: {optimizer.current_learning_rate:.3f}")


    #Backward pass
    activation_loss.backward(activation_loss.output, y_train)
    dense3.backward(activation_loss.dinputs)
    activation2.backward(dense3.dinputs)
    dense2.backward(activation2.dinputs)
    #TODO:dropout1.backward(dense2.dinputs)
    activation1.backward(dense2.dinputs)
    dense1.backward(activation1.dinputs)

    #Update weights and biases
    optimizer.pre_update_params()
    optimizer.update_params(dense1)
    optimizer.update_params(dense2)
    optimizer.update_params(dense3)
    optimizer.post_update_params()

flatten.forward(X_valid)
dense1.forward(flatten.output)
activation1.forward(dense1.output)

dense2.forward(activation1.output)
activation2.forward(dense2.output)

dense3.forward(activation2.output)
loss = activation_loss.forward(dense3.output, y_valid)

predictions = np.argmax(activation_loss.output, axis = 1)
accuracy = np.mean(predictions == y_valid)
print("\n")
print("\n")
print(f"Model testing :::::: acc: {accuracy:.3f}, loss: {loss:.3f}")


parameter_saver = Layer_Save_Load()
parameter_saver.save_neural_network(path = "./test/neural_network_one", layers = [flatten, dense1, activation1, dense2, activation2, dense3, activation_loss], optimizer = optimizer)

parameter_saver.rebuild_neural_network(path = "./test/neural_network_one.npz")