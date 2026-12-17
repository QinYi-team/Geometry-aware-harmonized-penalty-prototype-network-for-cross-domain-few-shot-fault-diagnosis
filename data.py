import os
from path import CWRU, SEU
from torch.utils.data import DataLoader, Dataset, Sampler
import random
import numpy as np
from sklearn.preprocessing import normalize
import pandas as pd
import learn2learn as l2l

N_each_class_train = 20
N_each_class_test = 200

def accuracy(predictions, targets):
    predictions = predictions.argmax(dim=-1).view(targets.shape)
    return (predictions == targets).sum().float() / targets.shape[0]
def sample_label_shuffle(data, label):
    index = [i for i in range(len(data))]
    np.random.shuffle(index)
    data = data[index]
    label = label[index]
    return data, label
def normalization(x): 
    x = normalize(x, norm='l2', axis=1)
    return np.asarray(x)
def get_data_csv(file_dir, num=100000, header=0, shift_step=200, start_position=0):
    data = pd.read_csv(file_dir, header=header, skiprows=range(1, start_position+1)).values.reshape(-1)
    while data.shape[0] < num:
        header = header + shift_step
        data_ = pd.read_csv(file_dir, header=header).values.reshape(-1)
        data = np.concatenate((data, data_), axis=0)
    data = data[:num]
    return data

class Data:
    def __init__(self):
        self.train = CWRU
        self.test = SEU
        
    def get_data(self, train_mode, n_each_class, sample_len=1024, normalize=True):
        data_file = self.train if train_mode else self.test
        data_size = n_each_class * sample_len
        n_way = len(data_file)
        data_set = []
        for i in range(n_way):
            if train_mode:
                data = get_data_csv(file_dir=data_file[i], num=data_size, header=0, shift_step=200, start_position=100)
            else:
                data = get_data_csv(file_dir=data_file[i], num=data_size, header=0, shift_step=200, start_position=data_size + 10000)
            data = data.reshape(-1, sample_len)
            data = normalization(data) if normalize else data
            data_set.append(data)
        data_set = np.stack(data_set, axis=0)
        data_set = np.asarray(data_set, dtype=np.float32)
        label = np.arange(n_way, dtype=np.int32).reshape(n_way, 1)
        label = np.repeat(label, n_each_class, axis=1)
        return data_set, label

class Dataset(Dataset):
    def __init__(self, mode):
        self.sample_len = 1024
        self.__getdata__(mode)
    def __getdata__(self, mode):
        if mode == 'train':
            data = Data().get_data(train_mode=True, n_each_class=N_each_class_train,
                                        sample_len=self.sample_len, normalize=True)
            self.x, self.y = data[0], data[1]
        else:
            data = Data().get_data(train_mode=False, n_each_class=N_each_class_test,
                                        sample_len=self.sample_len, normalize=True)
            if mode == 'validation':
                self.x, self.y = data[0], data[1]
            elif mode == 'test':
                self.x, self.y = data[0], data[1]
            else:
                exit('Mode error')
        self.x = self.x.reshape([-1, 1, self.sample_len])
        self.y = self.y.reshape(-1)
        print(f'x-shape: {self.x.shape}, y-shape: {self.y.shape}')

    def __getitem__(self, item):
        x = self.x[item]
        y = self.y[item]
        return x, y 
    def __len__(self):
        return len(self.x)


class Meta_Dataset(Dataset):
    def __init__(self, mode):
        self.sample_len = 1024
        self.__getdata__(mode)
    def __getdata__(self, mode):
        if mode == 'train':
            data = Data().get_data(train_mode=True, n_each_class=N_each_class_train,
                                        sample_len=self.sample_len, normalize=True)
            self.x, self.y = data[0], data[1]
        else:
            data = Data().get_data(train_mode=False, n_each_class=N_each_class_test,
                                        sample_len=self.sample_len, normalize=True)
            if mode == 'validation':
                self.x, self.y = data[0], data[1]
            elif mode == 'test':
                self.x, self.y = data[0], data[1]
            else:
                exit('Mode error')
        self.x = self.x.reshape([-1, 1, self.sample_len])
        self.y = self.y.reshape(-1)
        self.x, self.y = sample_label_shuffle(self.x, self.y)
        print(f'x-shape: {self.x.shape}, y-shape: {self.y.shape}')
    def __getitem__(self, item):
        x = self.x[item]
        y = self.y[item]
        return x, y
    def __len__(self):
        return len(self.x)