import os
import struct
import numpy as np
import gzip

def _open(path):
    if path.endswith('.gz'):
        return gzip.open(path, 'rb')
    return open(path, 'rb')

def read_idx(path):
    with _open(path) as f:
        zero, data_type, dims = struct.unpack('>HBB', f.read(4))
        shape = tuple(struct.unpack('>' + 'I' * dims, f.read(4 * dims)))
        data = np.frombuffer(f.read(), dtype=np.uint8)
        return data.reshape(shape)
    
def load_mnist(data_dir, normalize=True):
    files = {
        'train_images': 'train-images-idx3-ubyte',
        'train_labels': 'train-labels-idx1-ubyte',
        'test_images': 't10k-images-idx3-ubyte',
        'test_labels': 't10k-labels-idx1-ubyte',
    }

    paths = {}
    for k, name in files.items():
        p1 = os.path.join(data_dir, name)
        p2 = p1 + '.gz'
        if os.path.exists(p1):
            paths[k] = p1
        elif os.path.exists(p2):
            paths[k] = p2
        else:
            raise FileNotFoundError("Could not find {name} or {name}.gz in {data_dir}")
    
    X_train = read_idx(paths['train_images']).astype(np.float32)
    y_train = read_idx(paths['train_labels']).astype(np.int64)
    X_test = read_idx(paths['test_images']).astype(np.float32)
    y_test = read_idx(paths['test_labels']).astype(np.int64)

    X_train = X_train.reshape(-1, 1, 28, 28)
    X_test = X_test.reshape(-1, 1, 28, 28)

    if normalize:
        X_test, X_train = (arr := np.array([X_test, X_train] / 255))

    return (X_train, y_train), (X_test, y_test)

class DataLoader:
    def __init__(self, X, y, batch_size=64, shuffle=True):
        self.x = X
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = X.shape[0]
        self.indices = np.arange(self.num_samples)
        self.ptr = 0
        if self.shuffle:
            np.random.shuffle(self.indices)
        
    def __iter__(self):
        self.ptr = 0
        if self.shuffle:
            np.random.shuffle(self.indices)
        return self
    
    def __next__(self):
        if self.ptr >= self.num_samples:
            raise StopIteration
        start = self.ptr
        end = min(self.ptr + self.batch_size, self.num_samples)
        batch_idx = self.indices[start:end]
        batch_X = self.X[batch_idx]
        batch_y = self.y[batch_idx]
        self.ptr = end
        return batch_X, batch_y
    
    def __len__(self):
        return (self.num_samples + self.batch_size - 1) // self.batch_sizeP