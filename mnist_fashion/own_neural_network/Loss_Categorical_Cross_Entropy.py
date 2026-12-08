import numpy as np
from Loss import Loss

class Loss_Categorical_Cross_Entropy(Loss):
    def forward(self, y_pred, y_true):
        samples_number = len(y_pred)

        #Cliping the data to ignore big/small outliers
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)

        correct_confidence = y_pred_clipped[range(samples_number), y_true]
        negative_log_likelihood = -np.log(correct_confidence)
        
        return negative_log_likelihood