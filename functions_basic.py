# -*- coding: utf-8 -*-
import torch
import numpy as np
from scipy.stats import wasserstein_distance

"""
=================================================
Functions - Basic
*   Flattening
*   Parameter implant
*   Normalize elements in a list
*   Wasserstein distance between two 2D arrays
*   Symmetrizing a numpy matrix (maybe not used)
=================================================
"""

cuda = True if torch.cuda.is_available() else False
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor

# Flatten all trainable weights and return into analog channel input (complex)
class weights_into_analog():         
    def __init__(self, model):
        self.model = model

        for l, w in enumerate(self.model.parameters()):
            flat_w = torch.flatten(w)
            
            if l==0:
                self.weights_flat = flat_w
            else:
                self.weights_flat = torch.cat((self.weights_flat, flat_w))

        d = len(self.weights_flat)//2
        self.theta_re = self.weights_flat[:d]
        self.theta_im = self.weights_flat[d:]
        self.d = d

    def transform(self, return_length=True):
        x_i = self.theta_re + 1j*self.theta_im
        if return_length==False:
            return x_i
        else:
            return x_i, self.d

# Flatten a Pytorch model into Pytorch tensor
def flatten_model(model):
    for l, w in enumerate(model.parameters()):
        flat_w = torch.flatten(w)
        if l==0:
            weights_flat = flat_w
        else:
            weights_flat = torch.cat((weights_flat, flat_w))
    return weights_flat

# Manually set a model's parameters with given a 1-D flat weights list
def set_model_weights(model, weights_torch):
    idx = 0
    for l, w in enumerate(model.parameters()):
        w_shape = w.data.shape
        w_shape_flat = np.prod(np.asarray(w_shape)).astype(int)
        weight_implant = torch.reshape(weights_torch[idx:idx+w_shape_flat], w_shape)
        w.data = weight_implant

        idx += w_shape_flat

# Returns a normalized list
def ListNormalize(listt):
    summ = sum(listt)
    return [float(element)/summ for element in listt]

# Wasserstein dist.
def Wasserstein_2d(a, b, reduction="batchmean"):
    if cuda:
        a, b = Tensor.cpu(a), Tensor.cpu(b)
    # a and b are 2-D (size: num_batch * num_classes) probability distribution with the same array size
    d = []
    length = min(len(a), len(b))
    for sample in range(length):
        d_sample = wasserstein_distance(a[sample], b[sample])
        d.append(d_sample)
    if reduction=='mean':
        return d
    else: # batchmean
        return np.mean(d)

# Returns symmetric numpy matrix.
def symmetrize(a, leave='triu'):
    if leave=='triu':
        return np.triu(a) + np.triu(a).T - np.diag(a.diagonal())
    elif leave=='tril':
        return np.tril(a) + np.tril(a).T - np.diag(a.diagonal())
