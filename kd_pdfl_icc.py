# -*- coding: utf-8 -*-
"""
# Requirements
"""

import numpy as np
from numpy.random import permutation as permu
import matplotlib
import matplotlib.pyplot as plt
from scipy import io
from scipy.stats import wasserstein_distance
from sklearn import manifold
import cmath, math
import argparse
import os
from operator import add
from math import pi
import copy

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.autograd import Variable  

import torchvision
from torchvision import datasets
import torchvision.transforms as transforms
from torch.utils.data import Dataset, Subset, DataLoader
from sklearn.metrics import confusion_matrix

from google.colab import files, drive
import pickle

import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

import datetime, gc, random
import json, pandas as pd, zipfile
import matplotlib.pyplot as plt
from itertools import cycle
from sklearn.cluster import MeanShift, estimate_bandwidth
# file
import zipfile

# Data preprocessing
import datetime
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import precision_recall_fscore_support as score
from sklearn.model_selection import train_test_split
#from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Visualization
from matplotlib import pyplot as plt
import folium
import seaborn as sns
sns.set_theme(style="ticks", color_codes=True)
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots


# parameter opimization
from sklearn.model_selection import GridSearchCV

# Validation
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

cuda = True if torch.cuda.is_available() else False
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
LongTensor = torch.cuda.LongTensor if cuda else torch.LongTensor


datasets_chosen = {
    'cifar10': datasets.CIFAR10,
    'cifar100': datasets.CIFAR100,
    'mnist': datasets.MNIST,
    'fashionmnist': datasets.FashionMNIST
}
dataset_train_args = {
    'cifar10': {'train': True, 'download': True},
    'cifar100': {'train': True, 'download': True},
    'mnist': {'train': True, 'download': True},
    'fashionmnist': {'train': True, 'download': True}
}
dataset_test_args = {
    'cifar10': {'train': False, 'download': True},
    'cifar100': {'train': False, 'download': True},
    'mnist': {'train': False, 'download': True},
    'fashionmnist': {'train': False, 'download': True}
}
dataset_n_channels = {
    'portotaxi': 1,
    'iotdevices': 1,
    'cifar10': 3,
    'cifar100': 3,
    'mnist': 1,
    'fashionmnist': 1
}
dataset_img_size = {
    'portotaxi': 8,
    'iotdevices': 296,
    'cifar10': 32,
    'cifar100': 32,
    'mnist': 28,
    'fashionmnist': 28
}
dataset_num_classes = {
    'portotaxi': None, # linear regression
    'iotdevices': 9,
    'cifar10': 10,
    'cifar100': 100,
    'mnist': 10,
    'fashionmnist': 10
}
dataset_transforms = {
    'cifar10': transforms.Compose([transforms.ToTensor(),
                                   transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]),
    'cifar100': transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]),
    'mnist': transforms.Compose([transforms.Resize(28),
                                 transforms.ToTensor()]),
    'fashionmnist': transforms.Compose([transforms.ToTensor()])
}
default_hyperparams = {
    'portotaxi': {'lr': 3.3e-5},
    'iotdevices': {'lr': 3e-4},
    'cifar10': {'lr': 0.01, 'k': 10, 'hidden': 256},
    'cifar100': {'lr': 2e-4, 'k': 10, 'hidden': 256},
    'mnist': {'lr': 0.03, 'k': 10, 'hidden': 64},
    'fashionmnist': {'lr': 1e-3, 'k': 10, 'hidden': 64}
}
dataset_maximum_delay = { # max_delay (tau_d in papers)
    'mnist': 1,
    'fashionmnist': 7.5
}
dataset_task_optimizer = {
    'imagec': {'iotdevices': torch.optim.SGD,
               'mnist': torch.optim.SGD, 'fashionmnist': torch.optim.SGD,
               'cifar10': torch.optim.SGD, 'cifar100': torch.optim.SGD},
    'linreg': {'portotaxi': torch.optim.SGD, 'mnist': torch.optim.Adam, 'fashionmnist': torch.optim.Adam}
}
task_loss_fn = {
    'imagec': {'iotdevices': nn.CrossEntropyLoss(),
               'mnist': nn.CrossEntropyLoss(), 'fashionmnist': nn.CrossEntropyLoss(),
               'cifar10': nn.CrossEntropyLoss(), 'cifar100': nn.CrossEntropyLoss()},
    'linreg': {'portotaxi': nn.MSELoss()}
}


"""# Mount GDrive & Typeset"""
drive.mount('/content/drive')


"""
## (FROM .py FILE) Image classfication functions

***Functions - Learning***

*   Custom Dataset
*   Test with test set
*   Test with local set (=Validation)
*   Collaborative Knowledge distillation (Co-distillation)
*   Intermediate output extracter
"""

class CustomDataset(torch.utils.data.Dataset): 
    def __init__(self, images, targets, transform=None):
        self.images = images
        self.targets = targets
        self.transform = transform

    # return total number of data
    def __len__(self): 
        return len(self.images)

    # return the data mapped to the given index (form: PyTorch Tensor)
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        if cuda:
            x = self.images[idx]
            y = self.targets[idx]
        else:
            x = Tensor(self.images[idx])
            #y = Tensor(self.targets[idx])
            y = self.targets[idx]
        if self.transform:
            x = self.transform(x)

        return x, y

"""
===============================================================
Functions - Learning

*   Test with test set
*   Test with local set (=Validation)
*   Collaborative Knowledge distillation (Co-distillation)
*   Intermediate output extracter
===============================================================
"""

dataset_n_channels = {
    'portotaxi': 1,
    'iotdevices': 1,
    'cifar10': 3,
    'cifar100': 3,
    'mnist': 1,
    'fashionmnist': 1
}
dataset_img_size = {
    'portotaxi': 8,
    'iotdevices': 296,
    'cifar10': 32,
    'cifar100': 32,
    'mnist': 28,
    'fashionmnist': 28
}
dataset_task_optimizer = {
    'imagec': {'iotdevices': torch.optim.SGD,
               'mnist': torch.optim.SGD, 'fashionmnist': torch.optim.SGD,
               'cifar10': torch.optim.SGD, 'cifar100': torch.optim.SGD},
    'linreg': {'portotaxi': torch.optim.SGD, 'mnist': torch.optim.Adam, 'fashionmnist': torch.optim.Adam}
}
task_loss_fn = {
    'imagec': {'iotdevices': nn.CrossEntropyLoss(),
               'mnist': nn.CrossEntropyLoss(), 'fashionmnist': nn.CrossEntropyLoss(),
               'cifar10': nn.CrossEntropyLoss(), 'cifar100': nn.CrossEntropyLoss()},
    'linreg': {'portotaxi': nn.MSELoss()}
}

# Test func. returns accuracy
def Test(model, test_loader, TYPE, TASK='imagec', return_mse=True):
    if TYPE=='portotaxi' or TYPE=='iotdevices':
        img_size = (dataset_img_size[TYPE],)
    else:
        img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])
    criterion = task_loss_fn[TASK][TYPE]

    total, correct = 0, 0
    mse = 0
    with torch.no_grad():
        for batch, (images, targets) in enumerate(test_loader):
            if TYPE=='iotdevices':
                targets = F.one_hot(targets.type(torch.int64), num_classes=num_classes)
                if len(targets)<=1:
                    break
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            input_size = (len(images),) + img_size
            test_inputs = Variable(images.view(input_size))

            outputs = model(test_inputs)
            predictions = torch.max(outputs, 1)[1]
            mse_batch = criterion(outputs, targets.float())
            if TYPE=='iotdevices':
                correct += (predictions == torch.max(targets, 1)[1]).sum()
            else:
                correct += (predictions == targets).sum()
            total += len(targets)
            mse += mse_batch

    accuracy = correct * 100 / total

    if return_mse:
        mse /= (batch+1)
        return accuracy, mse
    else:
        return accuracy

def Validation(ext_model, local_dataloader, TYPE, extract_logits=True, TASK='imagec'):
    if TYPE=='portotaxi' or TYPE=='iotdevices':
        img_size = (dataset_img_size[TYPE],)
    else:
        img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])
    criterion = task_loss_fn[TASK][TYPE]

    loss_j = 0.0
    with torch.no_grad():
        for step, (images, targets) in enumerate(local_dataloader):
            if TYPE=='iotdevices':
                targets = F.one_hot(targets.type(torch.int64), num_classes=num_classes) 
                if len(targets)<=1:
                    break
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            input_size = (len(images),) + img_size

            validation_inputs = Variable(images.view(input_size))
            targets = Variable(targets)
            
            outputs = ext_model(validation_inputs)
            loss_step = criterion(outputs, targets.float())
            if cuda:
                loss_step = loss_step.item()
            loss_j += loss_step

            if extract_logits:
                logits_j_step = torch.exp(outputs)
                if step==0:
                    logits_j = logits_j_step
                else:
                    logits_j = torch.cat((logits_j, logits_j_step))
                        
    if extract_logits:
        return loss_j, logits_j
    else:
        return loss_j

def LocalUpdate(node, lr, TYPE, extract_logits=True, TASK='imagec'):
    if TYPE=='portotaxi' or TYPE=='iotdevices':
        img_size = (dataset_img_size[TYPE],)
    else:
        img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])
    criterion = task_loss_fn[TASK][TYPE]

    dataloader, optim, model = node.trainloader, node.optim, node.model
    optim = dataset_task_optimizer[TASK][TYPE](model.parameters(), lr=lr)

    # Local update
    for step, (images, targets) in enumerate(dataloader):
        if TYPE=='iotdevices':
            targets = F.one_hot(targets.type(torch.int64), num_classes=num_classes) 
            if len(targets)<=1:
                break
        if cuda:
            images, targets = images.cuda(), targets.cuda()
        input_size = (len(images),) + img_size

        train_inputs = Variable(images.view(input_size))
        targets = Variable(targets)
        
        # Forward pass 
        outputs = model(train_inputs)
        loss = criterion(outputs, targets.float())

        if extract_logits:
            logits = torch.exp(outputs)
        
        # Initializing a gradient as 0 so there is no mixing of gradient among the batches
        optim.zero_grad()
        
        # Propagating the error backward
        loss.backward()
        
        # Optimizing the parameters
        optim.step()
        
        node.model, node.optim = model, optim

    if extract_logits:
        return loss.item(), logits
    else:
        return loss.item()

def extract_intermediate_features(model, return_layers, train_inputs, keep_output=False):
    features = {}
    def get_features(name):
        def hook(model, input, output):
            features[name] = output.detach()
        return hook

    keys = return_layers.keys()
    #model.fc2.register_forward_hook(get_features('fc2'))
    for key in keys:
        layer = getattr(model, key)
        layer.register_forward_hook(get_features(key))
    outputs = model(train_inputs)
    if keep_output:
        features['out'] = outputs.detach()
    return features
  
# Knowledge Distillation: returns intermediate outputs from two models
def MidGetter(model, ext_model, dataloader, TYPE, tail_layer='fc2', softmax=False, temperature=None):
    if TYPE=='portotaxi' or TYPE=='iotdevices':
        img_size = (dataset_img_size[TYPE],)
    else:
        img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])
    return_layers={tail_layer: 'midlayer'}
    
    with torch.no_grad():
        for step, (images, targets) in enumerate(dataloader):
            if TYPE=='iotdevices':
                #targets = F.one_hot(targets.type(torch.int64), num_classes=num_classes) 
                if len(targets)<=1:
                    break
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            input_size = (len(images),) + img_size

            train_inputs = Variable(images.view(input_size))
            targets = Variable(targets)

            # Extract intermediate output from local model
            z_i_step = extract_intermediate_features(model, return_layers, train_inputs, keep_output=False)
            z_i_step = z_i_step[tail_layer]
            
            # Extract intermediate output from external model
            z_j_step = extract_intermediate_features(ext_model, return_layers, train_inputs, keep_output=False)
            z_j_step = z_j_step[tail_layer]

            if step==0:
                z_i, z_j = z_i_step, z_j_step
            else:
                z_i, z_j = torch.cat((z_i, z_i_step)), torch.cat((z_j, z_j_step))
        
    if softmax:
        z_i, z_j = F.softmax(z_i/temperature, dim=1), F.softmax(z_j/temperature, dim=1)
    
    return z_i, z_j

"""### Neural nets with various output dimension"""

"""
========================
Neural nets
========================
"""
class TaxiNet(nn.Module):    
    def __init__(self, out_dim=2):
        super(TaxiNet, self).__init__()
        self.lin1 = nn.Linear(in_features=8, out_features=2)
        
    def forward(self, x):
        out = self.lin1(x) 
        #out = self.lin2(out)       
        return out

class IoTNet(nn.Module):
    def __init__(self, out_dim=9):
        super(IoTNet, self).__init__()  
        self.norm = nn.BatchNorm1d(296)
        self.relu = nn.ReLU()      
        self.fc1 = nn.Linear(296, 128)
        self.fc2 = nn.Linear(128, out_dim)

    def forward(self, x):
        x = self.norm(x)
        x = self.relu(self.fc1(x))
        z = self.fc2(x)
        out = F.log_softmax(z, dim=1)
        return out

class FashionCNN(nn.Module):    
    def __init__(self, out_dim=10):
        super(FashionCNN, self).__init__()
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.fc1 = nn.Linear(in_features=64*6*6, out_features=600)
        self.drop1 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(in_features=600, out_features=100)
        self.drop2 = nn.Dropout(0.25)
        self.fc3 = nn.Linear(in_features=100, out_features=out_dim)
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = self.drop1(self.fc1(out))
        out = self.drop2(self.fc2(out))
        out = self.fc3(out)
        
        return out
      
class FashionCNN_simple(nn.Module):
    def __init__(self, out_dim=10):
        super(FashionCNN_simple, self).__init__()
        
        self.layer1 = nn.Sequential( 
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.fc1 = nn.Linear(in_features=128*7*7, out_features=100)
        self.drop = nn.Dropout(0.25)
        self.fc2 = nn.Linear(in_features=100, out_features=out_dim)
        
    def forward(self, x):
        out = self.layer1(x)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.drop(out)
        out = self.fc2(out)
        
        out = F.log_softmax(out, dim=1)
        
        return out

class Net(nn.Module):
    def __init__(self, out_dim=10):
        super(Net, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.MaxPool2d(2)
        )
        self.drop1 = nn.Dropout(0.25)
        self.drop2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(128*3*3, 128)
        self.fc2 = nn.Linear(128, out_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.drop1(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        z = self.fc2(x)
        out = F.log_softmax(z, dim=1)
        return out

class Cifar10CNN_simple(nn.Module):
    def __init__(self, out_dim=10):
        super(Cifar10CNN_simple, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1) # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        out = self.fc3(x)
        return out

class Cifar10CNN(nn.Module):
    def __init__(self, out_dim=10):
        super(Cifar10CNN, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # output: 64 x 16 x 16

            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # output: 128 x 8 x 8

            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # output: 256 x 4 x 4

            nn.Flatten())
        self.fc1 = nn.Linear(256*4*4, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, out_dim)
        
    def forward(self, x):
        x = self.layer1(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        out = self.fc3(x)
        return out

neural_net = {
    'imagec': {'iotdevices': IoTNet,'mnist': Net, 'fashionmnist': FashionCNN, 'cifar10': Cifar10CNN},
    'linreg': {'portotaxi': TaxiNet}
}

"""## Dataset type"""


TYPE = 'iotdevices' # portotaxi, iotdevices, mnist, fashionmnist, cifar10
TASK = 'imagec' # imagec, linreg
 
def delete_first_column(csv_files):
    for idx, csv_file in enumerate(csv_files):
        first_column = csv_file.columns[0]
        # Delete first
        csv_file = csv_file.drop([first_column], axis=1)
        csv_files[idx] = csv_file
    return csv_files 
# Transform data into Tensor that has a range from 0 to 1
if TYPE=='portotaxi' or 'iotdevices':
    if TYPE=='portotaxi':
        # Reading The Data
        foldername = 'drive/MyDrive/Person_DSGD/IoT Dataset - Porto Taxi/'
    else:
        foldername = 'drive/MyDrive/Person_DSGD/IoT Dataset - IoT Devices/'

    X_train, y_train = pd.read_csv(foldername+"X_train.csv"), pd.read_csv(foldername+"y_train.csv")
    X_test, y_test = pd.read_csv(foldername+"X_test.csv"), pd.read_csv(foldername+"y_test.csv")

    csv_files = delete_first_column([X_train, y_train, X_test, y_test])
    if TYPE=='iotdevices':
        csv_files = delete_first_column(csv_files) # delete first two columns

    # csv dataset to tensor dataset
    X_train_torch, y_train_torch = torch.FloatTensor(csv_files[0].values), torch.FloatTensor(csv_files[1].values)
    y_train_torch = torch.flatten(y_train_torch)
    train_set = CustomDataset(images=X_train_torch, targets=y_train_torch)

    X_test_torch, y_test_torch = torch.FloatTensor(csv_files[2].values), torch.FloatTensor(csv_files[3].values)
    y_test_torch = torch.flatten(y_test_torch)
    test_set = CustomDataset(images=X_test_torch, targets=y_test_torch)
else:
    train_set = datasets_chosen[TYPE]("./data/%s" %TYPE,
                                    train=True,
                                    download=True,
                                    transform=dataset_transforms[TYPE])
    test_set = datasets_chosen[TYPE]("./data/%s" %TYPE,
                                    dataset_test_args[TYPE],
                                    transform=dataset_transforms[TYPE])

"""## Call basic functions

*   Flattening
*   Parameter implant
*   Normalize elements in a list
*   Wasserstein distance between two 2D arrays
*   Symmetrizing a numpy matrix (maybe not used)
*   Save a result class object as a pickle file
"""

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
def flatten_model(model, tail_layer=None):
    for l, (layer_name, w) in enumerate(model.named_parameters()):
        flat_w = torch.flatten(w)
        if l==0:
            weights_flat = flat_w
        else:
            weights_flat = torch.cat((weights_flat, flat_w))
        if tail_layer is not None:
            if layer_name == tail_layer + '.bias':
                break
    return weights_flat

# Manually set a model's parameters with given a 1-D flat weights list
def set_model_weights(model, weights_torch):
    idx = 0
    length_weights_torch = len(weights_torch)
    for l, w in enumerate(model.parameters()):
        if idx < length_weights_torch:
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

def save_pickle(env, filename):
    with open('complete_env_%s.pickle' %filename, 'wb') as handle:
        pickle.dump(env, handle, protocol=pickle.HIGHEST_PROTOCOL)
    files.download('complete_env_%s.pickle' %filename)

def save_results(env):
    # Save simplified environment's results : accuracies, losses, the final graph, and confidence constants
    M = len(env.clients)
    result_only = build_env(M)
    result_only.hist_acc_avg = env.hist_acc_avg
    result_only.hist_mse_avg = env.hist_mse_avg
    result_only.hist_loss_avg = env.hist_loss_avg
    result_only.timeline = env.timeline
    result_only.mu = [env.mu_1, env.mu_2]
    time_length = len(env.timeline)
    hist_acc_each, hist_mse_each, hist_loss_each = np.zeros((M, time_length)), np.zeros((M, time_length)), np.zeros((M, time_length))
    W_final = np.zeros((M, M))
    local_dist_each = np.zeros((M, opt.num_classes))
    for i in env.clients:
        node = getattr(env, 'node_%d' %i)
        hist_acc_each[i] = np.array(node.hist_acc)
        hist_mse_each[i] = np.array(node.hist_mse)
        hist_loss_each[i] = np.array(node.hist_loss)
        W_final[i,:] = np.array(node.w)
        local_dist_each[i,:] = np.array(node.local_dist)
        if hasattr(node, 'confidence'):
            W_final[i,i] = node.confidence
    result_only.hist_acc_each, result_only.hist_mse_each, result_only.hist_loss_each = hist_acc_each, hist_mse_each, hist_loss_each
    result_only.local_dist, result_only.w = local_dist_each, W_final

    return result_only

parser = argparse.ArgumentParser()
parser.add_argument("--num_epochs", type=int, default=1000, help="number of epochs of training")
parser.add_argument("--batch_size", type=int, default=32, help="size of the batches")
parser.add_argument("--num_local_test", type=int, default=100, help="number of local training samples for each client")
parser.add_argument("--num_classes", type=int, default=dataset_num_classes[TYPE], help="number of class labels")
parser.add_argument("--M", type=int, default=10, help="number of participating nodes")
parser.add_argument("--lr", type=float, default=default_hyperparams[TYPE]['lr'], help="learning rate")
parser.add_argument("--img_size", type=int, default=dataset_img_size[TYPE], help="size of each image dimension")
parser.add_argument("--channels", type=int, default=dataset_n_channels[TYPE], help="number of image channels")
parser.add_argument("--sample_interval", type=int, default=100, help="interval between image sampling")
parser.add_argument("--noise_std", type=float, default=1e-03, help="standard deviation of noise")
parser.add_argument("--mu_1", type=float, default=1, help="trade-off hyperparameter in similarity optimization")
parser.add_argument("--mu_2", type=float, default=0.1, help="trade-off hyperparameter in similarity optimization")
parser.add_argument("--z_dim", type=float, default=2, help="latent space dimension for vae")

opt = parser.parse_args(args=[])
print(opt)

cuda = True if torch.cuda.is_available() else False
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
LongTensor = torch.cuda.LongTensor if cuda else torch.LongTensor
#device = torch.device("cuda:0" if cuda else "cpu")

img_size = (opt.channels, opt.img_size, opt.img_size)

"""## Environment initialization"""

# Model / data parameters
num_classes = dataset_num_classes[TYPE]

class build_env():
    def __init__(self, num_clients, varout=False):
        self.clients = np.arange(num_clients)
        self.timeline = []
        self.hist_acc_avg = []
        self.hist_mse_avg = []
        self.hist_loss_avg = []
        self.varout = varout

    class Node():
        def __init__(self, prob_dist='iid', supplement=None, varout=False):
            self.w = [ 1/M for _ in range(M) ]
            self.varout = varout
            # Local model
            self.model = neural_net[TASK][TYPE]()
            if cuda:
                self.model.cuda()
            self.optim = dataset_task_optimizer[TASK][TYPE](self.model.parameters(), lr=opt.lr, momentum=0.9)
            

            # Allocate local training sets and test sets
            # Number of local training set is randomly chosen from uniform distribution between 15 and 100 (Variation of Zantedeschi20)
            num_local_train = np.random.randint(low=15, high=101)
            local_train_loader, local_validation_loader, local_dist = generate_dataloader(size=num_local_train, prob_dist=prob_dist, supplement=supplement)
            self.trainloader = local_train_loader
            self.validloader = local_validation_loader
            self.local_dist = local_dist

            # Number of local test set = 100
            self.testloader = generate_dataloader(default_dataset=test_set, size=100, prob_dist=local_dist, supplement=supplement, batch_size=32)

            # Computation time for each node
            self.comptime = [0.0]

            # distances from logits calculated from the models of neighboring nodes
            self.distances = np.zeros(M)

            # Received model params. from neighbors
            self.rcvd = []

            # History list; accuracy, mean square error, and loss
            self.hist_loss, self.hist_mse, self.hist_acc = [], [], []
    
    def initialize_env(self, prob_dist='dirichlet', supplement=0.01, display_dist=True):
        if display_dist:
            S = np.zeros((M, num_classes))
        
        for i in self.clients:
            # generate node 0 to node (N-1)
            if prob_dist == 'targeted':
                node_i = self.Node(prob_dist=prob_dist, supplement=supplement[i], varout=self.varout)
            else: 
                node_i = self.Node(prob_dist=prob_dist, supplement=supplement, varout=self.varout)
            
            # Set w_ii = 0 for all i
            node_i.w[i] = 0.0
            
            # Save node_i's initial settings
            setattr(self, 'node_%d' %i, node_i)

            # Local distribution (S_i)
            if display_dist:
                S[i] = node_i.local_dist

        # Display the data distribution in a bar plot
        if display_dist:
            display_distributions(S, prob_dist=prob_dist)
            self.S = S

def display_distributions(S, prob_dist):
    colors = plt.cm.Spectral(np.linspace(0,1,num_classes))   #colormap possible values = viridis, jet, Spectral
    S = S.transpose()
    left = [0.0 for _ in range(M)]
    for classe in range(num_classes):
        if classe==0:
            plt.barh(range(M), S[classe], color=colors[classe])
        else:
            left += S[classe-1]
            plt.barh(range(M), S[classe], left=left, color=colors[classe])

    plt.title("data distribution type: %s" % (prob_dist))
    plt.show()

def generate_dataloader(default_dataset=train_set, size=100, prob_dist='iid', supplement=None, batch_size=opt.batch_size):
    if prob_dist=='iid':
        local_dist = [1./num_classes for _ in range(num_classes)]
        classes_to_consider = range(num_classes)
    else:    
        if prob_dist=='dirichlet':
            concentration = supplement # Must be a 1-D float
            local_dist = list(np.random.dirichlet([concentration for _ in range(num_classes)]))
            classes_to_consider = range(num_classes)
        elif prob_dist=='targeted':
            target_labels, size = supplement[0], supplement[1] # Must be an array and an integer, respectively
            local_dist = [1/len(target_labels) if y in target_labels else 0 for y in range(num_classes)]
            classes_to_consider = target_labels
        elif isinstance(prob_dist, list):
            local_dist = prob_dist
            classes_to_consider = [y for y in range(num_classes) if local_dist[y]>0]

    idx = np.array([]).astype(int)
    for classe in classes_to_consider:
        if 'cifar' in TYPE: # Don't know why but transforming to whole targets list does not work in case of Cifar10 and Cifar100
            idx_classe = (torch.LongTensor(default_dataset.targets)==classe).nonzero()
        else:
            idx_classe = (default_dataset.targets==classe).nonzero()
        idx_classe = idx_classe.view(len(idx_classe))
        idx_classe = permu(idx_classe)[:int(size*local_dist[classe])]
        idx = np.append(idx, idx_classe)

    subset = Subset(train_set, idx)
    subset_loader = DataLoader(subset, batch_size=len(idx), shuffle=True, pin_memory=True)

    unpack = [(data, targets) for step, (data, targets) in enumerate(subset_loader) if step==0]
    images, targets = unpack[0][0], unpack[0][1]

    local_dataset = CustomDataset(images=images, targets=targets)
    local_dataset_loader_nonshuffle = DataLoader(local_dataset, batch_size=batch_size, shuffle=False)
    local_dataset_loader = DataLoader(local_dataset, batch_size=batch_size, shuffle=True) 

    if default_dataset == train_set:
        return local_dataset_loader, local_dataset_loader_nonshuffle, local_dist
    else:
        return local_dataset_loader

def column(matrix, i):
    return [row[i] for row in matrix]

"""# KD-PDFL"""

M = 10 # Number of participants
k = 5  # Number of one-hop neighbors in every iteration

casename = 'kdpdfl'

#Reading pickle file
env = pd.read_pickle(r'%sSimulation-221030/complete_env_untrained_M%d.pickle' %(foldername, M))
clients = env.clients

# Generate validation dataloader
for i in clients:
    node = getattr(env, 'node_%d' %i)
    _, node.validloader, _ = generate_dataloader(default_dataset=train_set, prob_dist=node.local_dist)


criterion = task_loss_fn[TASK][TYPE]
num_epochs = int(opt.num_epochs) * 10
weight_fix_time = 1000

# base confidence
conf_standard = 200

# boarder between base layers and personalized layers
tail_layer = 'fc2'

# hyperparameters for penalty and regularization terms
#mu_1, mu_2 = 0.5, 0.01 #fashionmnist
mu_1, mu_2 = 0.5, 0.1 #iotdevices
env.mu_1, env.mu_2 = mu_1, mu_2

LEARNING_RATE_KD = opt.lr*6

exchange_interval = 20
display_interval = 100

kdpdfl_foldername = "kdpdfl_M%d_k%d_exch%d_conf%d" %(M,k,exchange_interval,conf_standard)
os.makedirs(kdpdfl_foldername, exist_ok=True)


if M<10:
    colors_barh = np.array([[235, 0, 55],
                            [255, 79, 114],
                            [27, 53, 181],
                            [93, 130, 194],
                            [28, 120, 0],
                            [139, 163, 31],
                            ])/255
    sidecol = np.ones(len(colors_barh))
    sidecol = sidecol[..., None]  
    colors_barh = np.hstack((colors_barh, sidecol))
else:
    colors_barh = plt.cm.Spectral(np.linspace(0,1,M))   #colormap possible values = viridis, jet, Spectral

WT = np.zeros((M,M))

# Set confidence
for i in env.clients:
    node_i = getattr(env, 'node_%d' %i)
    node_i.confidence = len(node_i.trainloader.dataset.targets)/conf_standard

for t in range(1, num_epochs +1):
    # local learning only
    if t==1  or t%exchange_interval>1: #or t<100
        for client in clients:
            each = getattr(env, 'node_%d' %client)
            loss = LocalUpdate(each, lr=LEARNING_RATE_KD, TYPE=TYPE, extract_logits=False)
            each.loss = loss 

    elif t%exchange_interval==0:
    # even slot: averaging and superposition
        K_i = permu(clients)
        i = K_i[0]
        neighbors = K_i[1:k+1]
        S = np.array([1 if (client in neighbors) else 0 for client in clients]) # binary participants, excluding i

        node_i = getattr(env, 'node_%d' %i)
        _, logits_i = Validation(node_i.model, node_i.validloader, TYPE=TYPE)

        node_i.distances = np.zeros(M) # initialize
        for j in neighbors:
            node_j = getattr(env, 'node_%d' %j)
            # Transmission from j to i
            node_i.rcvd.append([node_j.model, j, t])
            
            if t < weight_fix_time:
                # Find the latent space representations (lsr in short) @ i
                (lsr_i, lsr_j) = MidGetter(node_i.model, node_j.model, node_i.validloader, TYPE, tail_layer, softmax=False, temperature=1.5)
                # Calculate Wasserstein distance @ i
                sim = Wasserstein_2d(lsr_i, lsr_j)
                node_i.distances[j] = sim
        
        # Update graph weight of star node i
        degree_i = sum(node_i.w)
        if degree_i and t < weight_fix_time:
            grad = mu_1*node_i.distances*S + mu_2* (-(1./degree_i)*S +  np.array(node_i.w)*S)
            gamma = 1. / ( mu_1*(np.linalg.norm(node_i.distances*S)) + mu_2 * (sum(S) + 1) )

            w_new = node_i.w - gamma * grad
            w_new = [0 if w<=0 else w for w in w_new] # to regularize every weight to be nonnegative
        else:
            w_new = copy.deepcopy(node_i.w)

        # normalize w[k] for k \in neighbors|{i}
        sum_w_new = sum(w_new*S)
        if sum_w_new:
            conf_i = node_i.confidence
            conf_i = min(conf_i, 1/M) # upper limit 
            FWFA = [element/(sum_w_new+conf_i) for element in w_new]
            FWFA[i] = conf_i/(sum_w_new+conf_i)
        else:
            FWFA = copy.deepcopy(w_new)
            FWFA[i] = 1.
        
        # model aggregation
        flat_model = flatten_model(node_i.model, tail_layer) * FWFA[i]
        for package in node_i.rcvd:
            flat_ext_model = flatten_model(package[0], tail_layer)
            flat_model = flat_model + FWFA[package[1]] * flat_ext_model
            set_model_weights(node_i.model, flat_model)

        if t<weight_fix_time:
            # Save updated aggregation weights
            node_i.w = w_new


    # odd slot: broadcast
    else:        
        flat_model_i = flatten_model(node_i.model, tail_layer)
        for j in neighbors:
            node_j = getattr(env, 'node_%d' %j)
            node_j.distances = np.zeros(M) # initialize
            S = np.array([1 if (client == i) else 0 for client in clients]) # binary participants, only i is included
            
            # j receives theta_i from star node i.
            node_j.rcvd.append([flat_model_i, i, t])
            
            set_model_weights(node_j.model, flat_model_i)


    # Empty rcvd
    for client in clients:
        node = getattr(env, 'node_%d' %client)
        node.rcvd = []
    
    if t==1 or t%50==0:
        acc_avg, mse_avg, loss_avg = 0, 0, 0
        for client in clients:
            node = getattr(env, 'node_%d' %client)
            # Test at the end of local step              
            acc, mse = Test(node.model, node.testloader, TYPE=TYPE)
            # Record histories of accuracy, mse, and loss
            node.hist_acc.append(acc.item())
            node.hist_mse.append(mse.item())
            node.hist_loss.append(node.loss)

            acc_avg += acc.item()/M
            mse_avg += mse.item()/M
            loss_avg += node.loss/M

            if client==clients[-1]:
                env.timeline.append(t)
                env.hist_acc_avg.append(acc_avg)
                env.hist_mse_avg.append(mse_avg)
                env.hist_loss_avg.append(loss_avg)

            if t%display_interval == 0: # Display interval
                if client==i:
                    print('epoch {:5d}: temp center {:2d}, acc {:.2f},     mse {:.3f}'.format(t, i, node.hist_acc[-1], node.hist_mse[-1]))
                if client==clients[-1]:
                    print('                         AVG.ACC {:.2f}, AVG.MSE {:.3f}'.format(acc_avg, mse_avg))


        # check distances and FWFA
        if t%display_interval==0 and t>100:
            display_distances = [round(d, 2) for d in node_i.distances]
            display_distances[i] = '%d' %i
            print("                Distances:", display_distances)
            display_w = [fw if idx != i else node_i.confidence for idx, fw in enumerate(node_i.w)]
            display_w = ListNormalize(display_w)
            display_w = [round(fw, 2) for fw in display_w]
            print("                Weights  :", display_w)

            # image of weight changes
            for client in clients:
                node_weight_display = getattr(env, 'node_%d' %client)
                if hasattr(node_weight_display, 'confidence'):
                    confidence_node_w = node_weight_display.confidence
                else:
                    confidence_node_w = len(node_weight_display.trainloader.dataset.targets)/conf_standard
                node_display_weights = [w if idx != client else confidence_node_w for idx, w in enumerate(node_weight_display.w)]
                WT[client] = ListNormalize(node_display_weights)
            WT = WT.T

            if t<weight_fix_time or t==num_epochs:
                #fig = plt.figure(figsize=(12, 9))
                fig = plt.figure()
                ax = fig.add_subplot()

                left = [0.0 for _ in range(M)]
                for j in clients:
                    if j==0:
                        ax.barh(range(M), WT[j], color=colors_barh[j])
                    else:
                        left += WT[j-1]
                        ax.barh(range(M), WT[j], left=left, color=colors_barh[j])

                ax.tick_params(axis='both')
                if M<10:
                    ax.legend('ABCDEF', loc="upper right", fontsize=9)
                elif M<20:
                    ax.legend(clients, bbox_to_anchor=(1.04,1), loc="upper left", fontsize=9)
                ax.set_xlabel('graph weights')
                ax.set_ylabel('users')
                plt.title("Weight distribution at t=%4d" %t)
                # Legend outside of the figure: https://stackoverflow.com/questions/4700614/how-to-put-the-legend-outside-the-plot-in-matplotlib
                filename = "%s/%04d.jpg" %(kdpdfl_foldername, t)
                plt.savefig(filename, format="jpg")
                plt.show()

"""## Save results as pickle"""

# Save results
result_only = save_results(env)
with open('results_M%d_kdpdfl_exch%d.pickle' %(M, exchange_interval), 'wb') as handle:
    pickle.dump(result_only, handle, protocol=pickle.HIGHEST_PROTOCOL)
files.download('results_M%d_kdpdfl_exch%d.pickle' %(M, exchange_interval))

env_kdpdfl = copy.deepcopy(env)

"""# Comparing with other alg.

## Local Learning only.
"""

env = build_env(M)
env.initialize_env(prob_dist='dirichlet', supplement=0.1, display_dist=True)
clients = env.clients
env_copy = copy.deepcopy(env)


# Save untrained environment in advance
save_pickle(env, 'untrained_M%d' %(M))

#Reading pickle file
env_standalone = pd.read_pickle(r'%s/Simulation-221030/complete_env_untrained_M%d.pickle' %(foldername, M))
clients = env_standalone.clients

criterion = task_loss_fn[TASK][TYPE]
exchange_interval = 50


# Train
for t in range(1, num_epochs+1):
    acc_avg, mse_avg, loss_avg = 0, 0, 0
    for i in clients:
        each = getattr(env_standalone, 'node_%d' %i)
        optim, model, trainloader = each.optim, each.model, each.trainloader
        loss = LocalUpdate(each, lr=opt.lr*0.1, TYPE=TYPE, extract_logits=False)
        each.loss = loss

    if t==1 or t%exchange_interval==0:
        acc_avg, loss_avg = 0, 0
        for client in clients:
            node = getattr(env_standalone, 'node_%d' %client)
            # Test at the end of local step              
            acc, mse = Test(node.model, node.testloader, TYPE, TASK='imagec')
            # Record loss and accuracy history
            node.hist_acc.append(acc.item())
            node.hist_mse.append(mse.item())
            node.hist_loss.append(node.loss)

            acc_avg += acc.item()/M
            mse_avg += mse.item()/M
            loss_avg += node.loss/M

            if client==clients[-1]:
                env_standalone.timeline.append(t)
                env_standalone.hist_acc_avg.append(acc_avg)
                env_standalone.hist_mse_avg.append(mse_avg)
                env_standalone.hist_loss_avg.append(loss_avg)

        if t%100==0:            
            print(' epoch {:3d}: **** avg acc {:.3f}, avg mse {:.3f}'.format(t, acc_avg, mse_avg))

"""### Save results as pickle"""

# Save untrained environment in advance
if not hasattr(env_standalone, 'mu_1'):
    env_standalone.mu_1, env_standalone.mu_2 = 0, 0
result_only = save_results(env_standalone)
with open('results_M%d_standalone.pickle' %M, 'wb') as handle:
    pickle.dump(result_only, handle, protocol=pickle.HIGHEST_PROTOCOL)
files.download('results_M%d_standalone.pickle' %M)

"""## FedAvg"""

casename = 'fedavg'
#Reading pickle file
env_fedavg = pd.read_pickle(r'%s/Simulation-221030/complete_env_untrained_M%d.pickle' %(foldername, M))
clients = env_fedavg.clients

criterion = task_loss_fn[TASK][TYPE]
exchange_interval = 20


for t in range(1, num_epochs+1):
# Local update only.
    if t%exchange_interval>=2 or t==1:
        for client in clients:
            each = getattr(env_fedavg, 'node_%d' %client)
            loss = LocalUpdate(each, lr=opt.lr, TYPE=TYPE, extract_logits=False)
            each.loss = loss 

        if t==1 or t%50==0:
            acc_avg, mse_avg, loss_avg = 0, 0, 0
            for client in clients:
                node = getattr(env_fedavg, 'node_%d' %client)
                # Test at the end of local step              
                acc, mse = Test(node.model, node.testloader, TYPE=TYPE)
                # Record histories of accuracy, mse, and loss
                node.hist_acc.append(acc.item())
                node.hist_mse.append(mse.item())
                node.hist_loss.append(node.loss)

                acc_avg += acc.item()/M
                mse_avg += mse.item()/M
                loss_avg += node.loss/M

                if client==clients[-1]:
                    env_fedavg.timeline.append(t)
                    env_fedavg.hist_acc_avg.append(acc_avg)
                    env_fedavg.hist_mse_avg.append(mse_avg)
                    env_fedavg.hist_loss_avg.append(loss_avg)

                if t%50 == 0 and client==clients[-1]: # Display interval
                    print("                 Avg test acc.:  %.2f" % acc_avg)

    # even slot: averaging and superposition
    elif t%exchange_interval==0:
        K_i = permu(clients)
        i = K_i[0] # Proxy center at epoch t
        neighbors = K_i[1:k+1]
        S = np.array([1 if (client in neighbors) else 0 for client in clients]) # binary participants, excluding i

        node_i = getattr(env_fedavg, 'node_%d' %i)

        _, logits_i = Validation(node_i.model, node_i.validloader, TYPE=TYPE)

        losses = np.zeros(M)
        losses[i] = node_i.loss

        node_i.distances = np.zeros(M) # initialize
        total_num_localpoints = 0
        for j in neighbors:
            node_j = getattr(env_fedavg, 'node_%d' %j)
            # Transmission from j to i
            node_i.rcvd.append([node_j.model, j, t, len(node_j.trainloader.dataset.targets)])
            losses[j] = node_j.loss
            total_num_localpoints += len(node_j.trainloader.dataset.targets)
        
        FWFA_float = 1/total_num_localpoints
        
        # model aggregation
        flat_model = flatten_model(node_i.model, tail_layer) * FWFA_float #* len(node_i.trainloader.dataset.targets)
        for package in node_i.rcvd:
            flat_ext_model = flatten_model(package[0], tail_layer)
            flat_model = flat_model + FWFA_float * package[3] * flat_ext_model
            set_model_weights(node_i.model, flat_model)


    # odd slot: broadcast
    else:        
        flat_model_i = flatten_model(node_i.model, tail_layer)
        for j in neighbors:
            node_j = getattr(env_fedavg, 'node_%d' %j)
            node_j.distances = np.zeros(M) # initialize
            S = np.array([1 if (client == i) else 0 for client in clients]) # binary participants, only i is included
            
            # j receives theta_i from star node i.
            node_j.rcvd.append([flat_model_i, i, t])
            set_model_weights(node_j.model, flat_model_i)


    # Empty rcvd
    for client in clients:
        node = getattr(env_fedavg, 'node_%d' %client)
        node.rcvd = []


    if t==1 or t%50==0:
        acc_avg, mse_avg, loss_avg = 0, 0, 0
        for client in clients:
            node = getattr(env_fedavg, 'node_%d' %client)
            # Test at the end of local step              
            acc, mse = Test(node.model, node.testloader, TYPE=TYPE)
            # Record loss and accuracy history
            node.hist_acc.append(acc.item())
            node.hist_mse.append(mse.item())
            node.hist_loss.append(node.loss)

            acc_avg += acc.item()/M
            mse_avg += mse.item()/M
            loss_avg += node.loss/M

            if client==clients[-1]:
                env_fedavg.timeline.append(t)
                env_fedavg.hist_acc_avg.append(acc_avg)
                env_fedavg.hist_mse_avg.append(mse_avg)
                env_fedavg.hist_loss_avg.append(loss_avg)

            if t%100 == 0: # Display interval
                if client==i:
                    print('epoch {:5d}: temp center {:2d}, acc {:.2f},     mse {:.3f}'.format(t, i, node.hist_acc[-1], node.hist_mse[-1]))
                if client==clients[-1]:
                    print('                         AVG.ACC {:.2f}, AVG.MSE {:.3f}'.format(acc_avg, mse_avg))

"""### Save results as pickle"""

# Save untrained environment in advance
if not hasattr(env_fedavg, 'mu_1'):
    env_fedavg.mu_1, env_fedavg.mu_2 = 0, 0
result_only = save_results(env_fedavg)
with open('results_M%d_fedavg.pickle' %M, 'wb') as handle:
    pickle.dump(result_only, handle, protocol=pickle.HIGHEST_PROTOCOL)
files.download('results_M%d_fedavg.pickle' %M)

"""## FedAvg + Fine-tuning

### Local update func. for finetuning
"""

def LocalUpdate_finetune(model, dataloader, lr, TYPE, TASK='imagec', optim=None):
    if TYPE=='portotaxi' or TYPE=='iotdevices':
        img_size = (dataset_img_size[TYPE],)
    else:
        img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])
    criterion = task_loss_fn[TASK][TYPE]

    if optim is None:
        optim = torch.optim.Adadelta(model.parameters(), lr=lr)

    # Local update
    for step, (images, targets) in enumerate(dataloader):
        if TYPE=='iotdevices':
            targets = F.one_hot(targets.type(torch.int64), num_classes=num_classes) 
            if len(targets)<=1:
                break
        if cuda:
            images, targets = images.cuda(), targets.cuda()
        input_size = (len(images),) + img_size

        train_inputs = Variable(images.view(input_size))
        targets = Variable(targets)
        
        # Forward pass 
        outputs = model(train_inputs)
        loss = criterion(outputs, targets.float())
        
        # Initializing a gradient as 0 so there is no mixing of gradient among the batches
        optim.zero_grad()
        
        # Propagating the error backward
        loss.backward()
        
        # Optimizing the parameters
        optim.step()

    return loss, model

"""### Main - 1) FedAvg"""

casename = 'fedavgplus'

#Reading pickle file
env_fedavgplus = pd.read_pickle(r'%s/Simulation-221030/complete_env_untrained_M%d.pickle' %(foldername, M))
clients = env_fedavgplus.clients

criterion = task_loss_fn[TASK][TYPE]
exchange_interval = 20
num_epochs = int(opt.num_epochs)

tail_layer = 'fc2'

for t in range(1, num_epochs+1):
    # Local update only.
    if t%exchange_interval>=2 or t==1:
        for client in clients:
            each = getattr(env_fedavgplus, 'node_%d' %client)
            loss = LocalUpdate(each, lr=opt.lr, TYPE=TYPE, extract_logits=False)
            each.loss = loss 

        if t==1 or t%50==0:
            acc_avg, mse_avg, loss_avg = 0, 0, 0
            for client in clients:
                node = getattr(env_fedavgplus, 'node_%d' %client)
                # Test at the end of local step              
                acc, mse = Test(node.model, node.testloader, TYPE=TYPE)
                # Record histories of accuracy, mse, and loss
                node.hist_acc.append(acc.item())
                node.hist_mse.append(mse.item())
                node.hist_loss.append(node.loss)

                acc_avg += acc.item()/M
                mse_avg += mse.item()/M
                loss_avg += node.loss/M

                if client==clients[-1]:
                    env_fedavgplus.timeline.append(t)
                    env_fedavgplus.hist_acc_avg.append(acc_avg)
                    env_fedavgplus.hist_mse_avg.append(mse_avg)
                    env_fedavgplus.hist_loss_avg.append(loss_avg)

                if t%50 == 0 and client==clients[-1]: # Display interval
                    print("Local learning only. avg acc:  %.2f" % acc_avg)

    # even slot: averaging and superposition
    elif t%exchange_interval==0:
        K_i = permu(clients)
        i = K_i[0] # Proxy center at epoch t
        neighbors = K_i[1:k+1]
        S = np.array([1 if (client in neighbors) else 0 for client in clients]) # binary participants, excluding i

        node_i = getattr(env_fedavgplus, 'node_%d' %i)

        _, logits_i = Validation(node_i.model, node_i.validloader, TYPE=TYPE)

        losses = np.zeros(M)
        losses[i] = node_i.loss

        node_i.distances = np.zeros(M) # initialize
        total_num_localpoints = 0
        for j in neighbors:
            node_j = getattr(env_fedavgplus, 'node_%d' %j)
            # Transmission from j to i
            node_i.rcvd.append([node_j.model, j, t, len(node_j.trainloader.dataset.targets)])
            losses[j] = node_j.loss
            total_num_localpoints += len(node_j.trainloader.dataset.targets)
        
        FWFA_float = 1/total_num_localpoints
        
        # model aggregation
        flat_model = flatten_model(node_i.model, tail_layer) * FWFA_float
        for package in node_i.rcvd:
            flat_ext_model = flatten_model(package[0], tail_layer)
            flat_model = flat_model + FWFA_float * package[3] * flat_ext_model
            set_model_weights(node_i.model, flat_model)


    # odd slot: broadcast
    else:        
        flat_model_i = flatten_model(node_i.model, tail_layer)
        for j in neighbors:
            node_j = getattr(env_fedavgplus, 'node_%d' %j)
            node_j.distances = np.zeros(M) # initialize
            S = np.array([1 if (client == i) else 0 for client in clients]) # binary participants, only i is included
            
            # j receives theta_i from star node i.
            node_j.rcvd.append([flat_model_i, i, t])
            set_model_weights(node_j.model, flat_model_i)


    # Empty rcvd
    for client in clients:
        node = getattr(env_fedavgplus, 'node_%d' %client)
        node.rcvd = []


    if t==1 or t%50==0:
        acc_avg, mse_avg, loss_avg = 0, 0, 0
        for client in clients:
            node = getattr(env_fedavgplus, 'node_%d' %client)
            # Test at the end of local step              
            acc, mse = Test(node.model, node.testloader, TYPE=TYPE)
            # Record loss and accuracy history
            node.hist_acc.append(acc.item())
            node.hist_mse.append(mse.item())
            node.hist_loss.append(node.loss)

            acc_avg += acc.item()/M
            mse_avg += mse.item()/M
            loss_avg += node.loss/M

            if client==clients[-1]:
                env_fedavgplus.timeline.append(t)
                env_fedavgplus.hist_acc_avg.append(acc_avg)
                env_fedavgplus.hist_mse_avg.append(mse_avg)
                env_fedavgplus.hist_loss_avg.append(loss_avg)

            if t%100 == 0: # Display interval
                if client==i:
                    print('epoch {:5d}: temp center {:2d}, acc {:.2f},     mse {:.3f}'.format(t, i, node.hist_acc[-1], node.hist_mse[-1]))
                if client==clients[-1]:
                    print('                         AVG.ACC {:.2f}, AVG.MSE {:.3f}'.format(acc_avg, mse_avg))


# Save half-trained fedavg environment
save_pickle(env_fedavgplus, 'fedavgplus_halfdone_M%d' %M)

"""### Main - 2) Fine-tuning"""

del env_fedavgplus

#Reading pickle file
env_fedavgplus = pd.read_pickle(r'%s/Simulation-221030/complete_env_fedavgplus_halfdone_M%d.pickle' %(foldername, M))
clients = env_fedavgplus.clients

# Fine-tuning
lr_list = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1]
#lr_list = [1e-4, 3e-4, 5e-4, 1e-3, 3e-3]
#lr_list = [1e-5, 3e-5, 5e-5, 1e-4, 3e-4]
#lr_list = [1e-7, 3e-7, 5e-7, 1e-6, 3e-6]
#lr_list = [1e-6, 3e-6, 5e-6, 1e-5, 3e-5]

num_epochs = env_fedavgplus.timeline[-1] + int(opt.num_epochs)*9

# generate validation dataloader
for i in clients:
    node = getattr(env_fedavgplus, 'node_%d' %i)
    node.model_copy_list = [  (0, copy.deepcopy(node.model)) for _ in range(len(lr_list))]
    node.validloader, _, _ = generate_dataloader(default_dataset=train_set, prob_dist=node.local_dist)

num_epochs_finetune = env_fedavgplus.timeline[-1] + 100

print('finetuning....')
for t in range(env_fedavgplus.timeline[-1]+1, num_epochs+1):
    if t%exchange_interval>=2 or t==env_fedavgplus.timeline[-1]+1:
        if t<num_epochs_finetune:
        # Local learning as a learning rate finding procedure
            for client in clients:
                each = getattr(env_fedavgplus, 'node_%d' %client)
                for idx, lr in enumerate(lr_list):
                    loss, model = LocalUpdate_finetune(each.model_copy_list[idx][1], each.trainloader, lr=lr, TYPE=TYPE)

                    # Validation
                    test_tuple = Test(model, each.validloader, TYPE=TYPE, return_mse=True)
                    acc, mse = test_tuple[0].item(), test_tuple[1].item()
                    each.model_copy_list[idx] = (mse, model)

                each.finetune_mse_list = [package[0] for package in each.model_copy_list]
                chosen_lr_idx = np.argmin(each.finetune_mse_list)
                chosen_model = each.model_copy_list[chosen_lr_idx][1]
                
                # Save the chosen model as a final model
                each.model, each.chosen_lr = copy.deepcopy(chosen_model), lr_list[chosen_lr_idx]
                each.loss = loss.item()
        else:
            # Local learning only
            for client in clients:
                each = getattr(env_fedavgplus, 'node_%d' %client)
                loss, each.model = LocalUpdate_finetune(each.model, each.trainloader, lr=each.chosen_lr, TYPE=TYPE)
                each.loss = loss.item()

    elif t==num_epochs_finetune:
        print('finetuning done!')


    # even slot: averaging and superposition
    elif t%exchange_interval==0:
        K_i = permu(clients)
        i = K_i[0] # Proxy center at epoch t
        neighbors = K_i[1:k+1]
        S = np.array([1 if (client in neighbors) else 0 for client in clients]) # binary participants, excluding i

        node_i = getattr(env_fedavgplus, 'node_%d' %i)

        _, logits_i = Validation(node_i.model, node_i.validloader, TYPE=TYPE)

        losses = np.zeros(M)
        losses[i] = node_i.loss

        node_i.distances = np.zeros(M) # initialize
        for j in neighbors:
            node_j = getattr(env_fedavgplus, 'node_%d' %j)
            # Transmission from j to i
            node_i.rcvd.append([node_j.model, j, t])
            losses[j] = node_j.loss
        
        FWFA_float = 1/(sum(S)+1)
        
        # model aggregation
        flat_model = flatten_model(node_i.model, tail_layer) * FWFA_float
        for package in node_i.rcvd:
            flat_ext_model = flatten_model(package[0], tail_layer)
            flat_model = flat_model + FWFA_float * flat_ext_model
            set_model_weights(node_i.model, flat_model)

    #odd slot: broadcast
    else:        
        flat_model_i = flatten_model(node_i.model, tail_layer)
        for j in neighbors:
            node_j = getattr(env_fedavgplus, 'node_%d' %j)            
            # j receives theta_i from star node i.
            node_j.rcvd.append([flat_model_i, i, t])
            set_model_weights(node_j.model, flat_model_i)

    # Empty rcvd
    for client in clients:
        node = getattr(env_fedavgplus, 'node_%d' %client)
        node.rcvd = []


    if t==1 or t%50==0:
        acc_avg, mse_avg, loss_avg = 0, 0, 0
        for client in clients:
            node = getattr(env_fedavgplus, 'node_%d' %client)
            # Test at the end of local step              
            acc, mse = Test(node.model, node.testloader, TYPE=TYPE)
            # Record loss and accuracy history
            node.hist_acc.append(acc.item())
            node.hist_mse.append(mse.item())
            node.hist_loss.append(node.loss)

            acc_avg += acc.item()/M
            mse_avg += mse.item()/M
            loss_avg += node.loss/M

            if client==clients[-1]:
                env_fedavgplus.timeline.append(t)
                env_fedavgplus.hist_acc_avg.append(acc_avg)
                env_fedavgplus.hist_mse_avg.append(mse_avg)
                env_fedavgplus.hist_loss_avg.append(loss_avg)

            if t%50 == 0: # Display interval
                if client==i:
                    print('epoch {:5d}: temp center {:2d}, acc {:.2f},     mse {:.3f}'.format(t, i, node.hist_acc[-1], node.hist_mse[-1]))
                if client==clients[-1]:
                    print('                         AVG.ACC {:.2f}, AVG.MSE {:.3f}'.format(acc_avg, mse_avg))
"""### Save results as pickle"""

# Save untrained environment in advance
if not hasattr(env_fedavgplus, 'mu_1'):
    env_fedavgplus.mu_1, env_fedavgplus.mu_2 = 0, 0
result_only = save_results(env_fedavgplus)
with open('results_M%d_fedavgplus.pickle' %M, 'wb') as handle:
    pickle.dump(result_only, handle, protocol=pickle.HIGHEST_PROTOCOL)
files.download('results_M%d_fedavgplus.pickle' %M)

for client in clients:
    node = getattr(env_fedavgplus, 'node_%d' %client)
    # Test at the end of local step              
    acc, mse = Test(node.model, node.testloader, TYPE=TYPE)
    print('epoch {:4d} client {:2d}: acc {:.2f}, mse {:.3f}, chosen lr {}'.format(t, client, acc.item(), mse.item(), node.chosen_lr))

"""# Performance evaluation

## Average test accuracy
"""

fig, (ax1, ax2, ax3) = plt.subplots(1,3, figsize=(21, 4))
sns.set(style="darkgrid")
fig.suptitle('Performance evaluation - %s' %casename)
ax1.plot(env.timeline, env.hist_acc_avg, linewidth=3)
ax1.set_xlabel('t', fontsize=16)
ax1.set_ylabel('Test accuracy', fontsize=16, fontweight='bold')
ax1.tick_params(axis='both', labelsize=14)
#ax1.set_ylim([85, 97])
plt.xticks(fontsize=14)

ax2.plot(env.timeline, env.hist_mse_avg, linewidth=3)
ax2.set_xlabel('t', fontsize=16)
ax2.set_ylabel('MSE', fontsize=16, fontweight='bold')
ax2.tick_params(axis='both', labelsize=14)
plt.xticks(fontsize=14)

ax3.plot(env.timeline, env.hist_loss_avg, linewidth=3)
ax3.set_xlabel('t', fontsize=16)
ax3.set_ylabel('Local loss', fontsize=16, fontweight='bold')
ax3.tick_params(axis='both', labelsize=14)
#ax2.set_ylim([-0.01, 2.0])

plt.savefig('performance_M%d_%s.pdf' % (M, casename), format="pdf")
#files.download('performance_M%d_%s.pdf' % (M, casename))
plt.show()

"""## Comparisons"""

legend = ['Local training',
          'FedAvg',
          'FedAvg+',
          'KD-PDFL (ours)']

#Reading pickle file
result_standalone = pd.read_pickle(r'%sSimulation-221030/results_M%d_standalone.pickle' %(foldername, M))
result_fedavg = pd.read_pickle(r'%sSimulation-221030/results_M%d_fedavg.pickle' %(foldername, M))
result_fedavgplus = pd.read_pickle(r'%sSimulation-221030/results_M%d_fedavgplus.pickle' %(foldername, M))
result_kdpdfl = pd.read_pickle(r'%sSimulation-221030/results_M%d_kdpdfl.pickle' %(foldername, M))

with plt.style.context(("seaborn-darkgrid",)):
    fig, (ax1, ax2, ax3) = plt.subplots(1,3, figsize=(20, 4.5))
    #sns.set(style="darkgrid")
    #fig.suptitle('Performance evaluation - Comparison', fontsize=16, fontweight='bold')
    ax1.plot(result_standalone.timeline, result_standalone.hist_acc_avg, 'g:',linewidth=2)
    ax1.plot(result_fedavg.timeline, result_fedavg.hist_acc_avg, 'r-.', linewidth=2)
    ax1.plot(result_fedavgplus.timeline, result_fedavgplus.hist_acc_avg, 'b--', linewidth=2)
    ax1.plot(result_kdpdfl.timeline, result_kdpdfl.hist_acc_avg, 'k-',linewidth=2.5)
    ax1.set_xlabel('Epochs', fontsize=16)
    ax1.set_ylabel('Test accuracy', fontsize=16, fontweight='bold')
    ax1.tick_params(axis='both', labelsize=14)
    ax1.legend(legend, fontsize=11)
    plt.xticks(fontsize=14)

    ax2.plot(result_standalone.timeline, result_standalone.hist_mse_avg, 'g:',linewidth=2)
    ax2.plot(result_fedavg.timeline, result_fedavg.hist_mse_avg, 'r-.', linewidth=2)
    ax2.plot(result_fedavgplus.timeline, result_fedavgplus.hist_mse_avg, 'b--', linewidth=2)
    ax2.plot(result_kdpdfl.timeline, result_kdpdfl.hist_mse_avg, 'k-',linewidth=2.5)
    ax2.set_xlabel('Epochs', fontsize=16)
    ax2.set_ylabel('MSE', fontsize=16, fontweight='bold')
    ax2.tick_params(axis='both', labelsize=14)
    ax2.legend(legend, fontsize=11)
    plt.xticks(fontsize=14)

    ax3.plot(result_standalone.timeline, result_standalone.hist_loss_avg, 'g:',linewidth=2)
    ax3.plot(result_fedavg.timeline, result_fedavg.hist_loss_avg, 'r-.', linewidth=2)
    ax3.plot(result_fedavgplus.timeline, result_fedavgplus.hist_loss_avg, 'b--', linewidth=2)
    ax3.plot(result_kdpdfl.timeline, result_kdpdfl.hist_loss_avg, 'k-',linewidth=2.5)
    ax3.set_xlabel('Epochs', fontsize=16)
    ax3.set_ylabel('Local training loss', fontsize=16, fontweight='bold')
    ax3.tick_params(axis='both', labelsize=14)
    ax3.legend(legend, fontsize=11)
    #ax2.set_ylim([-0.01, 2.0])

    plt.savefig('performance_M%d.pdf' % (M), format="pdf")
    #files.download('performance_M%d.pdf' % (M))
    plt.show()