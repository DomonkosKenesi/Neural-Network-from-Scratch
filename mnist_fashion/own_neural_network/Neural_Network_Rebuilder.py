import numpy as np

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

#TODO: Build a custom error if the save NN is called on an untrained neural network 
    #NOTE: or just save the layers in order to reconstruct it without any new training



class Layer_Save_Load:
    DENSE_LAYER_SAVED_PARAMETERS = ["weights", "biases"]
    OPTIMIZER_SAVED_PARAMETERS = ["weight_momentums", "weight_cache", "bias_momentums", "bias_cache"]
    OPTIMIZER_SAVED_HYPERPARAMETERS = ["learning_rate", "current_learning_rate","decay", "epsilon", "beta_1", "beta_2", "iterations"]
    REGULARIZER_SAVED_PARAMETERS = ["weight_regularizer_l1", "weight_regularizer_l2", "bias_regularizer_l1", "bias_regularizer_l2"]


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


    def rebuild_neural_network(self, path):
        data = np.load(path)
        print(data)
        print("\n")
        print("\n")
        print("\n")
        #for element in data.files:
        #    print(element)
        self.layers = {}
        self.layers["Optimizer"] = {}
        for element in data.files:
            layer_elements = element.split("-")
            element_name = layer_elements[0]
            if element_name != "Optimizer":
                layer_number = int(layer_elements[1][0])
                if layer_number not in self.layers.keys():
                    self.layers[layer_number] = {"Layer_Name": element_name}
                    if len(layer_elements) > 2:
                        attribute = element.split("-")[2]
                        self.layers[layer_number][attribute] = data[element]
                else:   
                    if len(layer_elements) > 2  :
                        attribute = element.split("-")[2]
                        self.layers[layer_number][attribute] = data[element]
                    else:
                        self.layers[layer_number] = {"Layer_Name": element_name}

            else:
                tmp = layer_elements[1]
                self.layers["Optimizer"][tmp] = data[element]
        for element in self.layers.keys():
            if element == 1:
                print(self.layers[element].keys())


        



"""  #Load the dictionary in with the saved parameters
        
        #Load the trainable layers (no dropout layer)
        

        #Calculate if the new layer number matches the number of the saved layer
        number_of_layers = data["layer_number"]
        if number_of_layers != trainable_layers:
            #Raise my custom error
            raise Layer_Missmatch()

        for key, layer in enumerate(trainable_layers):
            #Checking if the new layers neuron number matches the saved neuron numbers
            if layer.weights.shape != data[f"layer{key}_weights"]:
                #Raise my custom error
                raise Weigth_Missmatch()
            
            for attribute in self.DENSE_LAYER_SAVED_PARAMETERS:
                setattr(layer, attribute, data["{key}_{attribute}"].copy())

        #Compare the new optimizer with the saved one before loading it
        saved_opimizer = str(data["optimizer_name"]) if "optimizer_name" in data else None
        new_optimizer = type(optimizer).__name__
        if saved_opimizer != new_optimizer:
            #Raise my custom error
            raise Optimizer_Missmatch()

        #Load the saved optimizer parameters in to the layer from the saved dictionary
        for key, layer in enumerate(trainable_layers):
            for attribute in self.OPTIMIZER_SAVED_PARAMETERS:
                if f"optimizer_{key}_{attribute}" in data:
                    setattr(layer, attribute, data[f"optimizer_{key}_{attribute}"].copy())
        #Add the saved iteration number instead of the new iteration number
        optimizer.iterations = int(data["optimizer_iterations"])
 """