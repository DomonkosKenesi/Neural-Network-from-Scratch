import numpy as np

class Parameter_Save_Load:

    SAVED_PARAMETERS = ["weights", "biases"]
    OPTIMIZER_SAVED_PARAMETERS = ["weight_momentums", "weight_cache", "bias_momentums", "bias_cache"]


    #This is needed for the further implemented dropout layers and activation functions and loss functions
    def trainable_layers(layers):
        return [layer for layer in layers if layer.hasattr("weights")]

    def save_params(self, path, layers, optimizer = None):
        #Collect the trainable layers
        trainable_layers = self.trainable_layers(layers)
        #Save the number of layers
        data = {"layer_number": len(trainable_layers)}

        #Iterate throught he layers
        for key, layer in enumerate(trainable_layers):
            #Saved the attribute in the data dictionary with its name
            for attribute in self.SAVED_PARAMETERS:
                data[f"layer{key}_{attribute}"] = getattr(layer, attribute)
            #Save the optimizer parameters of the layer into the dictionary
            for attribute in self.OPTIMIZER_SAVED_PARAMETERS:
                data[f"optimizer{key}_{attribute}"] = getattr(layer, attribute)
        
        #Save the optimizer name and iterations
        if optimizer is not None:
            data["optimizer_name"] = np.array(type(optimizer).__name__)
            data["optimizer_iterations"] = optimizer.iterations

        #Have to unpack the dictionary for the numpy savez function
        np.savez(path, **data)
        print(f"Saved {len(trainable_layers)} trainable layers to {path}")


    #TODO: Create the loader function to reload the model