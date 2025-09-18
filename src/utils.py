# helper functions: one_hot, accuracy, save/load checkpoints, simple timer
import numpy as np
import time

def one_hot(labels, num_classes=10):
    y = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    y[np.arange(labels.shape[0]), labels] = 1.0
    return y

def accuracy(pred_probs, labels):
    preds = np.argmax(pred_probs, axis=1)
    return (preds == labels).mean()

class Timer:
    def __init__(self):
        self.start = time.time()
    def elapsed(self):
        return time.time() - self.start