import numpy as np
class Layer:
    def forward(self, x):
        pass
    def backward(self, dout):
        pass
    def params(self):
        return []
    
class Conv2D(Layer):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        pass
    def forward(self, x):
        ...
    def backward(self, dout):
        pass

class MaxPool2D(Layer):
    def __init__(self, kernel_size, stride=None):
        pass
    def forward(self, x):
        pass
    def backward(self, dout):
        pass

class Flatten(Layer):
    def forward(self, x):
        self.input_shape = x.shape
        return x.reshape(x.shape[0], -1)
    def backward(self, dout):
        return dout.reshape(self.input_shape)
    
class Dense(Layer):
    def __init__(self, in_features, out_features):
        # Xavier/Glorot initialization
        limit = np.sqrt(6 / (in_features + out_features))
        self.w = np.random.uniform(-limit, limit, (in_features, out_features)).astype(np.float32)
        self.b = np.zeros(out_features, dtype = np.float32)
        self.dW = None
        self.db = None
        self.x = None
    def forward(self, x):
        self.x = x
        out = x @ self.w + self.b
        return out
    
    def backward(self, dout):
        N = self.x.shape[0]
        self.dW = self.x.T @ dout / N
        self.db = np.sum(dout, axis=0) / N
        dx = dout @ self.w.T
        return dx
    
    def params(self):
        return [
            {"param": self.w, "grad": self.dw, "name": "w", "layer":self},
            {"param": self.b, "grad": self.db, "name": "b", "layer":self},

        ]
    
