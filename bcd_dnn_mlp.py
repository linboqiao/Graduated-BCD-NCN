# coding: utf-8

# # Implementation of PIGD Algorithm for Training DNNs (3-layer MLP) for MNIST in PyTorch

# ## Import libraries

from __future__ import print_function, division
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torch.optim as optim
import torchvision
from torchvision import datasets, models, transforms, utils
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import time
import os
import copy

print("PyTorch Version:", torch.__version__)
print("Torchvision Version:", torchvision.__version__)
print("GPU is available?", torch.cuda.is_available())
dtype = torch.float
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ### Define functions for updating blocks

def updateV(U1,U2,W,b,rho,gamma): 
    _, d = W.size()
    I = torch.eye(d, device=device)
    U1 = nn.ReLU()(U1)
    _, col_U2 = U2.size()
    Vstar = torch.mm(torch.inverse(rho*(torch.mm(torch.t(W),W))+gamma*I), rho*torch.mm(torch.t(W),U2-b.repeat(1,col_U2))+gamma*U1)
    return Vstar

def updateWb(U, V, W, b, alpha, rho): 
    d,N = V.size()
    I = torch.eye(d, device=device)
    _, col_U = U.size()
    Wstar = torch.mm(alpha*W+rho*torch.mm(U-b.repeat(1,col_U),torch.t(V)),torch.inverse(alpha*I+rho*(torch.mm(V,torch.t(V)))))
    bstar = (alpha*b+rho*torch.sum(U-torch.mm(W,V), dim=1).reshape(b.size()))/(rho*N+alpha)
    return Wstar, bstar


# ### Define the proximal operator of the ReLU activation function

def relu_prox(a, b, gamma, d, N):
    val = torch.empty(d,N, device=device)
    x = (a+gamma*b)/(1+gamma)
    y = torch.min(b,torch.zeros(d,N, device=device))

    val = torch.where(a+gamma*b < 0, y, torch.zeros(d,N, device=device))
    val = torch.where(((a+gamma*b >= 0) & (b >=0)) | ((a*(gamma-np.sqrt(gamma*(gamma+1))) <= gamma*b) & (b < 0)), x, val)
    val = torch.where((-a <= gamma*b) & (gamma*b <= a*(gamma-np.sqrt(gamma*(gamma+1)))), b, val)
    return val


# ### Define the inertial update

def update_inertial(W, b, W_pre, b_pre, par): 
    W_u = W + par*(W_pre - W)
    b_u = b + par*(b_pre - b)   
    return W_u, b_u, W, b
    
def train(par, niter, results, dataname):
    
    data_dir = '~/.keras/datasets/'
    
    # Convert to tensor and scale to [0, 1]
    ts = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0,), (1,))])
    if dataname == 'mnist':
        ### Read in MNIST dataset
        mnist_trainset = datasets.MNIST(data_dir, train=True, download=True, transform=ts)
        mnist_testset = datasets.MNIST(data_dir, train=False, download=True, transform=ts)
        K = 10
    if dataname == 'cifar10':
        ### Read in cifar10 dataset
        mnist_trainset = datasets.CIFAR10(data_dir, train=True, download=True, transform=ts)
        mnist_testset = datasets.CIFAR10(data_dir, train=False, download=True, transform=ts)
        K = 10
    if dataname == 'cifar100':
        ### Read in CIFAR10 dataset
        mnist_trainset = datasets.CIFAR100(data_dir, train=True, download=True, transform=ts)
        mnist_testset = datasets.CIFAR100(data_dir, train=False, download=True, transform=ts)
        K = 100
    
    
    # Manipulate train set
    x_d0 = mnist_trainset[0][0].size()[0]
    x_d1 = mnist_trainset[0][0].size()[1]
    x_d2 = mnist_trainset[0][0].size()[2]
    N = x_d3 = len(mnist_trainset)
    x_train = torch.empty((N,x_d0*x_d1*x_d2), device=device)
    y_train = torch.empty(N, dtype=torch.long)
    for i in range(N): 
         x_train[i,:] = torch.reshape(mnist_trainset[i][0], (1, x_d0*x_d1*x_d2))
         y_train[i] = mnist_trainset[i][1]
    x_train = torch.t(x_train)
    y_one_hot = torch.zeros(N, K).scatter_(1, torch.reshape(y_train, (N, 1)), 1)
    y_one_hot = torch.t(y_one_hot).to(device=device)
    y_train = y_train.to(device=device)
    
    # Manipulate test set
    N_test = x_d3_test = len(mnist_testset)
    x_test = torch.empty((N_test,x_d0*x_d1*x_d2), device=device)
    y_test = torch.empty(N_test, dtype=torch.long)
    for i in range(N_test): 
         x_test[i,:] = torch.reshape(mnist_testset[i][0], (1, x_d0*x_d1*x_d2))
         y_test[i] = mnist_testset[i][1]
    x_test = torch.t(x_test)
    y_test_one_hot = torch.zeros(N_test, K).scatter_(1, torch.reshape(y_test, (N_test, 1)), 1)
    y_test_one_hot = torch.t(y_test_one_hot).to(device=device)
    y_test = y_test.to(device=device)
    
    
    # ## Main algorithm
    
    # ### Parameter initialization    
    seed = 40
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.manual_seed(seed)
    d0 = x_d0*x_d1*x_d2
    
    d1 = d2 = d3 = 1500
    d4 = K # Layers: input + 3 hidden + output
    W1 = 0.01*torch.randn(d1, d0, device=device)
    b1 = 0.1*torch.ones(d1, 1, device=device)
    W2 = 0.01*torch.randn(d2, d1, device=device)
    b2 = 0.1*torch.ones(d2, 1, device=device)
    W3 = 0.01*torch.randn(d3, d2, device=device)
    b3 = 0.1*torch.ones(d3, 1, device=device)
    W4 = 0.01*torch.randn(d4, d3, device=device)
    b4 = 0.1*torch.ones(d4, 1, device=device)
    
    W1_pre = 0.01*torch.randn(d1, d0, device=device)
    b1_pre = 0.1*torch.ones(d1, 1, device=device)
    W2_pre = 0.01*torch.randn(d2, d1, device=device)
    b2_pre = 0.1*torch.ones(d2, 1, device=device)
    W3_pre = 0.01*torch.randn(d3, d2, device=device)
    b3_pre = 0.1*torch.ones(d3, 1, device=device)
    W4_pre = 0.01*torch.randn(d4, d3, device=device)
    b4_pre = 0.1*torch.ones(d4, 1, device=device)
    
    
    U1 = torch.addmm(b1.repeat(1, N), W1, x_train)
    V1 = nn.ReLU()(U1)
    U2 = torch.addmm(b2.repeat(1, N), W2, V1)
    V2 = nn.ReLU()(U2)
    U3 = torch.addmm(b3.repeat(1, N), W3, V2)
    V3 = nn.ReLU()(U3)
    U4 = torch.addmm(b4.repeat(1, N), W4, V3)
    V4 = U4
    
    gamma = 1
    gamma1 = gamma2 = gamma3 = gamma4 = gamma
    
    rho = 1
    rho1 = rho2 = rho3 = rho4 = rho
    
    
    alpha = 5
    alpha1 = alpha2 = alpha3 = alpha4 = alpha5 = alpha6 = alpha7 = alpha8 = alpha9 = alpha10 = alpha
    
    loss1 = np.empty(niter)
    loss2 = np.empty(niter)
    accuracy_train = np.empty(niter)
    accuracy_test = np.empty(niter)
    time1 = np.empty(niter)
        
    # ### Training algorithm
    # Iterations
    start = time.time()
    for k in range(niter):
    
        # update V4
        V4 = (y_one_hot + gamma4*U4 + alpha1*V4)/(1 + gamma4 + alpha1)
        
        # update U4 
        U4 = (gamma4*V4 + rho4*(torch.mm(W4,V3) + b4.repeat(1,N)))/(gamma4 + rho4)
    
        # update W4 and b4
        W4, b4 = updateWb(U4,V3,W4,b4,alpha2,rho4)
        W4, b4, W4_pre, b4_pre = update_inertial(W4, b4, W4_pre, b4_pre, par)
        
        
        # update V3
        V3 = updateV(U3,U4,W4,b4,rho4,gamma3)
        
        # update U3
        U3 = relu_prox(V3,(rho3*torch.addmm(b3.repeat(1,N), W3, V2) + alpha3*U3)/(rho3 + alpha3),(rho3 + alpha3)/gamma3,d3,N)
        
        # update W3 and b3
        W3, b3 = updateWb(U3,V2,W3,b3,alpha4,rho3)
        W3, b3, W3_pre, b3_pre = update_inertial(W3, b3, W3_pre, b3_pre, par)
        
        # update V2
        V2 = updateV(U2,U3,W3,b3,rho3,gamma2)
        
        # update U2
        U2 = relu_prox(V2,(rho2*torch.addmm(b2.repeat(1,N), W2, V1) + alpha5*U2)/(rho2 + alpha5),(rho2 + alpha5)/gamma2,d2,N)
        
        # update W2 and b2
        W2, b2 = updateWb(U2,V1,W2,b2,alpha6,rho2)
        W2, b2, W2_pre, b2_pre = update_inertial(W2, b2, W2_pre, b2_pre, par)
    
        # update V1
        V1 = updateV(U1,U2,W2,b2,rho2,gamma1)
        
        # update U1
        U1 = relu_prox(V1,(rho1*torch.addmm(b1.repeat(1,N), W1, x_train) + alpha7*U1)/(rho1 + alpha7),(rho1 + alpha7)/gamma1,d1,N)
    
        # update W1 and b1
        W1, b1 = updateWb(U1,x_train,W1,b1,alpha8,rho1)
        W1, b1, W1_pre, b1_pre = update_inertial(W1, b1, W1_pre, b1_pre, par)
    
        a1_train = nn.ReLU()(torch.addmm(b1.repeat(1, N), W1, x_train))
        a2_train = nn.ReLU()(torch.addmm(b2.repeat(1, N), W2, a1_train))
        a3_train = nn.ReLU()(torch.addmm(b3.repeat(1, N), W3, a2_train))
        #print(torch.addmm(b4.repeat(1, N), W4, a3_train))
        pred = torch.argmax(torch.addmm(b4.repeat(1, N), W4, a3_train), dim=0)
    
        a1_test = nn.ReLU()(torch.addmm(b1.repeat(1, N_test), W1, x_test))
        a2_test = nn.ReLU()(torch.addmm(b2.repeat(1, N_test), W2, a1_test))
        a3_test = nn.ReLU()(torch.addmm(b3.repeat(1, N_test), W3, a2_test))
        pred_test = torch.argmax(torch.addmm(b4.repeat(1, N_test), W4, a3_test), dim=0)
        
        loss1[k] = gamma4/2*torch.pow(torch.dist(V4,y_one_hot,2),2).cpu().numpy()
        loss2[k] = loss1[k] + rho1/2*torch.pow(torch.dist(torch.addmm(b1.repeat(1,N), W1, x_train),U1,2),2).cpu().numpy()     +rho2/2*torch.pow(torch.dist(torch.addmm(b2.repeat(1,N), W2, V1),U2,2),2).cpu().numpy()     +rho3/2*torch.pow(torch.dist(torch.addmm(b3.repeat(1,N), W3, V2),U3,2),2).cpu().numpy()     +rho4/2*torch.pow(torch.dist(torch.addmm(b4.repeat(1,N), W4, V3),U4,2),2).cpu().numpy()
        
        # compute training accuracy
        correct_train = pred == y_train
        accuracy_train[k] = np.mean(correct_train.cpu().numpy())
        
        # compute validation accuracy
        correct_test = pred_test == y_test
        accuracy_test[k] = np.mean(correct_test.cpu().numpy())
        
        # compute training time
        stop = time.time()
        duration = stop - start
        time1[k] = duration
        
        # print results
        print('Epoch', k + 1, '/', niter, '\n', 
              '-', 'time:', time1[k], '-', 'sq_loss:', loss1[k], '-', 'tot_loss:', loss2[k], 
              '-', 'acc:', accuracy_train[k], '-', 'val_acc:', accuracy_test[k])
        results.at[k, str(par)+'_time'] = time1[k]
        results.at[k, str(par)+'_loss'] = loss1[k]
        results.at[k, str(par)+'_acc'] = accuracy_train[k]
        results.at[k, str(par)+'_val_acc'] = accuracy_test[k]
    
    return results






#####################################################################################################
# coding: utf-8

import os
import random
import numpy as np
np.random.seed(1337)  # for reproducibility
import keras
from keras import backend as K
from keras import optimizers
from keras.regularizers import l2
from keras.datasets import cifar10, cifar100, mnist
from keras.preprocessing.image import ImageDataGenerator
from keras.models import Model, Sequential
from keras.callbacks import ModelCheckpoint, EarlyStopping, LearningRateScheduler, ReduceLROnPlateau
from keras.layers import Input, Dense, Activation, Dropout, Flatten, BatchNormalization
from keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, AveragePooling2D
from keras.applications.imagenet_utils import preprocess_input, decode_predictions
from keras.applications.vgg16 import VGG16
from keras.applications.vgg19 import VGG19
from keras.applications.resnet50 import ResNet50
from keras.applications.xception import Xception
from keras.applications.mobilenet import MobileNet
from keras.applications.mobilenet_v2 import MobileNetV2
from keras.applications.inception_v3 import InceptionV3
from keras.applications.nasnet import NASNetMobile, NASNetLarge
from keras.applications.inception_resnet_v2 import InceptionResNetV2
from keras.applications.densenet import DenseNet121, DenseNet169, DenseNet201
from sklearn.externals import joblib


# 配置tensorflow利用显存方式
import tensorflow as tf
from keras.backend.tensorflow_backend import set_session
config = tf.ConfigProto()
#config.gpu_options.per_process_gpu_memory_fraction = 0.3
config.gpu_options.allow_growth=True 
#config.gpu_options.visible_device_list = "0"
set_session(tf.Session(config=config))

# Run our model
def get_model(N_classes, dim):
    model = Sequential()
    model.add(Dense(100, activation='relu', input_shape=(dim,)))
    model.add(Dropout(0.2))
    model.add(Dense(100, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(N_classes, activation='softmax'))
    return model

# Get the time of each epoch
class TimeHistory(keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.times = []

    def on_epoch_begin(self, batch, logs={}):
        self.epoch_time_start = time.time()

    def on_epoch_end(self, batch, logs={}):
        self.times.append(time.time() - self.epoch_time_start)
        
time_callback = TimeHistory()

# Run our model
def train_solvers(niter, results, dataname):
    if dataname == 'mnist':
        # Load the mnist data.
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        # Input image dimensions and model output
        num_classes = 10
        x_train = x_train.reshape(60000, -1)
        x_test = x_test.reshape(10000, -1)
    if dataname == 'cifar10':
        # Load the cifar10 data.
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        print(x_train.shape, x_test.shape)
        # Input image dimensions and model output
        num_classes = 10
        x_train = x_train.reshape(50000 , -1)        
        x_test = x_test.reshape(10000, -1)
    if dataname == 'cifar100':
        # Load the cifar100 data.
        (x_train, y_train), (x_test, y_test) = cifar100.load_data()
        # Input image dimensions and model output
        num_classes = 100
        x_train = x_train.reshape(50000 , -1)
        x_test = x_test.reshape(10000, -1)
    
    
    print('x_train shape:', x_train.shape)
    print(x_train.shape[0], 'train samples')
    print(x_test.shape[0], 'test samples')
    print('y_train shape:', y_train.shape)
    
    # Convert class vectors to binary class matrices.
    y_train = keras.utils.to_categorical(y_train, num_classes)
    y_test = keras.utils.to_categorical(y_test, num_classes)
    
    
    batch_size = x_train.shape[0]
    lr = 0.05
    epochs = niter
    sgd = optimizers.SGD(lr=lr, momentum=0.05, decay=0.0, nesterov=True)
    rmsprop = optimizers.RMSprop(lr=lr, rho=0.9, epsilon=None, decay=0.0)
    adagrad = optimizers.Adagrad(lr=lr, epsilon=None, decay=0.0)
    adadelta = optimizers.Adadelta(lr=lr, rho=0.95, epsilon=None, decay=0.0)
    adam = optimizers.Adam(lr=lr, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0, amsgrad=False)
    adamax = optimizers.Adamax(lr=lr, beta_1=0.9, beta_2=0.999, epsilon=None, decay=0.0)
    nadam = optimizers.Nadam(lr=lr, beta_1=0.9, beta_2=0.999, epsilon=None, schedule_decay=0.0)
    solvers = [sgd, rmsprop, adagrad, adadelta, adam, adamax, nadam]
    for solver in solvers:
        model = get_model(num_classes, x_train.shape[1])
        model.compile(optimizer=solver, loss='categorical_crossentropy', metrics=['accuracy'])
        history = model.fit(x_train, y_train,
                            batch_size=batch_size,
                            callbacks=[time_callback],
                            epochs=epochs,
                            validation_data=(x_test, y_test))
        deltatimes = time_callback.times
        results[solver.__class__.__name__+'_time'] = np.cumsum(deltatimes)
        results[solver.__class__.__name__+'_acc'] = history.history['acc']
        results[solver.__class__.__name__+'_val_acc'] = history.history['val_acc']
        results[solver.__class__.__name__+'_loss'] = history.history['loss']
        results[solver.__class__.__name__+'_val_loss'] = history.history['val_loss']
    return results






#########################################################################################
# The main program

datasets_names = ['cifar10', 'cifar100', 'mnist']

results = pd.DataFrame()
niter = 100

for dataname in datasets_names: 
    results = train_solvers(niter, results, dataname)
    results.to_csv('resutls_'+dataname+'.csv', index = False)
    
    pars = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.8, 1] # inertial params 
    for par in pars:
        results = train(par, niter, results, dataname)
        results.to_csv('resutls_'+dataname+'.csv', index = False)
