import numpy as np

class SGD:
    def __init__(self, param_list, lr=0.01, momentum=0.0):
        self.params = param_list
        self.lr = lr
        self.momentum = momentum
        self.vel = [np.zeros_like(p['param']) for p in self.params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.get('grad') is None:
                continue
            self.vel[i] = self.momentum * self.vel[i] - self.lr * p['grad']
            p['param'] += self.vel[i]

    def zero_grad(self):
        for p in self.params:
            p['grad'] = None

            