class Own_Flatten:
    def forward(self, inputs):        
        self.inputs = inputs
        self.output = self.inputs.reshape(self.inputs.shape[0], -1)