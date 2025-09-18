"""
Activation functions (forward + backward signatures) to be implemented.
Functions/classes to implement:
- ReLU
- Softmax + cross-entropy combined (for numerical stability)
"""
import numpy as np

def relu_forward(x):
    out = np.maximum(0, x)
    cache = x
    return out, cache

def relu_backward(dout, cache):
    x = cache
    dx = dout * (x > 0)
    return dx

def softmax_cross_entropy_loss(logits, labels_onehot):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    # Cross-entropy-loss
    N = logits.shape[0]
    correct_logprobs = -np.log(np.sum(probs * labels_onehot, axis=1) + 1e-12)
    loss = np.sum(correct_logprobs) / N

    dlogits = (probs - labels_onehot) / N

    return loss, dlogits

