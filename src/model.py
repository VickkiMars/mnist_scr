class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out
    
    def backward(self, dout):
        grad = dout
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad
    
    def params(self):
        ps=[]
        for layer in self.layers:
            for name, p in getattr(layer, 'params', lambda: [])():
                ps.append({
                    'param':p,
                    'name': name,
                    'layer': layer
                })
        return ps