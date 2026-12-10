import numpy as np
from Layer_Dense import Layer_Dense
from Activation_ReLU import Activation_ReLU
from Activation_Softmax import Activation_Softmax
from Joint_softmax_loss import Activation_Softmax_Loss_Categorical_Crossentropy
from Optimizer_Adam import Optimizer_Adam
from Own_Flatten import Own_Flatten

class Layer_Missmatch(Exception):
    def __init__(self):
        self.message = "Missmatch in the number of layers in the neural network while loading"
        super().__init__(self.message)

class Weigth_Missmatch(Exception):
    def __init__(self):
        self.message = "Missmatch in the number of weights in the neuron"
        super().__init__(self.message)

class Optimizer_Missmatch(Exception):
    def __init__(self):
        self.message = "Missmath in the new optimizer and the saved optimizer"
        super().__init__(self.message)

class Unknown_Class(Exception):
    def __init__(self, name):
        self.message = f"No valid mapping to {name}"
        super().__init__(self.message)



class Layer_Save_Load:
    DENSE_LAYER_SAVED_PARAMETERS = ["weights", "biases"]
    OPTIMIZER_SAVED_PARAMETERS = ["weight_momentums", "weight_cache", "bias_momentums", "bias_cache"]
    OPTIMIZER_SAVED_HYPERPARAMETERS = ["learning_rate", "current_learning_rate","decay", "epsilon", "beta_1", "beta_2", "iterations"]
    REGULARIZER_SAVED_PARAMETERS = ["weight_regularizer_l1", "weight_regularizer_l2", "bias_regularizer_l1", "bias_regularizer_l2"]
    MAPPING = {
        "Layer_Dense": Layer_Dense,
        "Activation_ReLU": Activation_ReLU,
        "Activation_Softmax": Activation_Softmax,
        "Activation_Softmax_Loss_Categorical_Crossentropy": Activation_Softmax_Loss_Categorical_Crossentropy,
        "Own_Flatten": Own_Flatten,
        "Optimizer_Adam": Optimizer_Adam,
    }
    

    def save_neural_network(self, path, layers, optimizer = None):

        #Save the number of layers
        #data = {"layer_number": len(layers)}
        data = {}
        #Iterate throught he layers
        for key, layer in enumerate(layers):
            layer_name = type(layer).__name__
            if hasattr(layer, "weights"):
            #if type(layer).__name__.startswith("Layer_"):
                #Saved the attribute in the data dictionary with its name
                for attribute in self.DENSE_LAYER_SAVED_PARAMETERS:
                    data[f"{layer_name}-{key}-{attribute}"] = getattr(layer, attribute)
                #Save the optimizer parameters of the layer into the dictionary
                for attribute in self.OPTIMIZER_SAVED_PARAMETERS:
                    if hasattr(layer, attribute):
                        data[f"{layer_name}-{key}-{attribute}"] = getattr(layer, attribute)
                #Saves the regularizer parameters
                for attribute in self.REGULARIZER_SAVED_PARAMETERS:
                    data[f"{layer_name}-{key}-{attribute}"] = getattr(layer, attribute)
            
            elif layer_name.startswith("Activation_"):
                data[f"Activation_Layer-{key}"] = type(layer).__name__
            else:
                #TODO: Rewrite for dropout layer to save parameters
                #Now it saves the Own_Flatten() layer only
                data[f"{layer_name}-{key}"] = layer_name
            
        #Save the optimizer name and parameters, hyperparamters
        if optimizer is not None:
            data["Optimizer-name"] = np.array(type(optimizer).__name__)
            for attribute in self.OPTIMIZER_SAVED_HYPERPARAMETERS:
                data[f"Optimizer-{attribute}"] = getattr(optimizer, attribute)

        #Have to unpack the dictionary for the numpy savez function
        np.savez(path, **data)
        print(f"Saved {len(layers)} trainable layers to {path}")


    def get_matching_class(self, name):
        if name in self.MAPPING:
            return self.MAPPING[name]
        else:
            raise Unknown_Class(name)


    def rebuild_neural_network(self, path):
        #Load the data into the data variable
        data = np.load(path)
        #Create the layer names and numbering dict
        layers = {}
        #Separate names and layer numbers and attributes
        for element in data.files:
            parts = element.split("-")
            #Skip optimizers because it is not a layer
            if parts[0] == "Optimiser":
                continue
            index = int(parts[1])
            #If it is a layer with no attributes add the whole element converted to string else add the first element the name of the layer
            layers[index] = str(data[element]) if len(parts) == 2 else parts[0]

        ordered_layers = [self.layers[i] for i in sorted(self.layers)]

        self.rebuilt_layers = []

        for key, layer_name in enumerate(ordered_layers):
            #Look up the matching class to the name
            cls = self.get_matching_class(layer_name)
            #reconstruct the original saved prefix of the dictionary element
            before_the_attr = f"{layer_name}-{key}"

            if f"{before_the_attr}-weights" in data:
                weights = data[f"{before_the_attr}-weights"]
                #Assign the input vector and number of the neurons
                n_inputs, n_neurons = weights.shape
                #Save the regularizer parameters in a dictionary which we can unpack later at the layer instantiation
                regularizer = {attr: float(data[f"{before_the_attr}-{attr}"]) for attr in self.REGULARIZER_SAVED_PARAMETERS}
                
                layer = cls(n_inputs, n_neurons, **regularizer)

                for attribute in (self.DENSE_LAYER_SAVED_PARAMETERS + self.OPTIMIZER_SAVED_PARAMETERS):
                    if f"{before_the_attr}-{attribute}" in data:
                        setattr(layer, attribute, data[f"{before_the_attr}-{attribute}"])
            else:
                #This is for layers without any input parameter like activation flatten for images
                layer = cls()
            self.rebuilt_layers.append(layer)

        optimizer = None
        if "Optimizer-name" in data:
            #Create the optimizer instance with the matching name from the mapping and the data
            optimizer_cls = self.get_matching_class(str(data["Optimizer-name"]))
            #Create the optimizer using the parameters saved
            optimizer = optimizer_cls(learning_rate = float(data["Optimizer-learning_rate"]), 
                                      decay = float(data["Optimizer-decay"]), 
                                      epsilon = float(data["Optimizer-epsilon"]), 
                                      beta_1 = float(data["Optimizer-beta_1"]), 
                                      beta_2 = float(data["Optimizer-beta_2"]))
            #Add the two remaning parameter which are not in the constructor to the optimizer
            optimizer.current_learning_rate = float(data["Optimizer-current_learning_rate"])
            optimizer.iterations = int(data[f"Optimizer-iterations"])

            #Return the rebuilt layers and the optimizer
            return self.rebuilt_layers, optimizer


        