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

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.autograd import Variable  

import torchvision
from torchvision import datasets
import torchvision.transforms as transforms
from torch.utils.data import Dataset, Subset, DataLoader
from sklearn.metrics import confusion_matrix

import pickle

cuda = True if torch.cuda.is_available() else False
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor
LongTensor = torch.cuda.LongTensor if cuda else torch.LongTensor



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
    'custom': 3,
    'imagenet': 3,
    'stl10': 3,
    'cifar10': 3,
    'mnist': 1,
    'fashionmnist': 1
}
dataset_img_size = {
    'imagenet': 256,
    'stl10': 96,
    'cifar10': 32,
    'mnist': 28,
    'fashionmnist': 28
}



# Test func. returns accuracy
def Test(model, test_loader, TYPE):
    img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])

    total, correct = 0, 0
    with torch.no_grad():
        for batch, (images, targets) in enumerate(test_loader):
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            '''targets_list.append(targets)'''

            input_size = (len(images),) + img_size

            test_inputs = Variable(images.view(input_size))

            outputs = model(test_inputs)

            '''predictions = torch.max(outputs, 1)[1].cuda()'''
            predictions = torch.max(outputs, 1)[1]
            correct += (predictions == targets).sum()
            total += len(targets)

    accuracy = correct * 100 / total
    return accuracy

def Validation(ext_model, local_dataloader, TYPE, extract_logits=True):
    img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])

    loss_j = 0.0
    with torch.no_grad():
        for step, (images, targets) in enumerate(local_dataloader):
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            input_size = (len(images),) + img_size

            validation_inputs = Variable(images.view(input_size))
            targets = Variable(targets)
            
            outputs = ext_model(validation_inputs)
            loss_step = nn.CrossEntropyLoss()(outputs, targets)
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

def LocalUpdate(node, lr, TYPE, extract_logits=True):
    img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])

    dataloader, optim, model = node.trainloader, node.optim, node.model
    optim = torch.optim.SGD(model.parameters(), lr=lr)

    # Local update
    for step, (images, targets) in enumerate(dataloader):
        if cuda:
            images, targets = images.cuda(), targets.cuda()
        input_size = (len(images),) + img_size

        train_inputs = Variable(images.view(input_size))
        targets = Variable(targets)
        
        # Forward pass 
        outputs = model(train_inputs)
        loss = nn.CrossEntropyLoss()(outputs, targets)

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
def MidGetter(model, ext_model, dataloader, TYPE, softmax=False, temperature=None):
    img_size = (dataset_n_channels[TYPE], dataset_img_size[TYPE], dataset_img_size[TYPE])
    return_layers={'fc2': 'finallayer'}
    
    with torch.no_grad():
        for step, (images, targets) in enumerate(dataloader):
            if cuda:
                images, targets = images.cuda(), targets.cuda()
            input_size = (len(images),) + img_size

            train_inputs = Variable(images.view(input_size))
            targets = Variable(targets)

            # Extract intermediate output from local model
            z_i_step = extract_intermediate_features(model, return_layers, train_inputs, keep_output=False)
            z_i_step = z_i_step['fc2']
            
            # Extract intermediate output from external model
            z_j_step = extract_intermediate_features(ext_model, return_layers, train_inputs, keep_output=False)
            z_j_step = z_j_step['fc2']

            if step==0:
                z_i, z_j = z_i_step, z_j_step
            else:
                z_i, z_j = torch.cat((z_i, z_i_step)), torch.cat((z_j, z_j_step))
        
    if softmax:
        z_i, z_j = F.softmax(z_i/temperature, dim=1), F.softmax(z_j/temperature, dim=1)
    
    return z_i, z_j  



"""
========================
Neural nets
========================
"""
      
class FashionCNN_simple(nn.Module):
    def __init__(self):
        super(FashionCNN_simple, self).__init__()
        
        self.layer1 = nn.Sequential( 
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
            #nn.MaxPool2d(2)
        )
        
        self.fc1 = nn.Linear(in_features=128*7*7, out_features=100)
        self.drop = nn.Dropout(0.25)
        self.fc2 = nn.Linear(in_features=100, out_features=10)
        
    def forward(self, x):
        out = self.layer1(x)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.drop(out)
        out = self.fc2(out)
        
        out = F.log_softmax(out, dim=1)
        # added to make the output be prob. dist. (if perform exp(out))
        
        return out

class Net(nn.Module):
    def __init__(self):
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
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.layer1(x)
        x = self.drop1(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        z = self.fc2(x)
        out = F.log_softmax(z, dim=1)
        return out
