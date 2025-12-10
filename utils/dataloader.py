import pickle
import random

import torch, copy
import numpy as np
import torch.utils.data
from utils.load_dataset import load_st_dataset
from utils.normalization import NScaler, MinMax01Scaler, MinMax11Scaler, StandardScaler, ColumnMinMaxScaler

def normalize_dataset(data, normalizer, column_wise=False):
    '''
    data.shape:(T, N, F)
    '''
    if normalizer == 'max01':#归一化到0~1之间
        if column_wise:
            # 按列计算最小值和最大值，每列独立归一化。
            # axis=0: 沿着时间维度T求最小值
            # 结果shape: (1, N, F)
            minimum = data.min(axis=0, keepdims=True)  # 保持维度，便于广播
            maximum = data.max(axis=0, keepdims=True)
        else:
            # 全局计算最小值和最大值，所有数据使用相同的归一化参数
            minimum = data.min()
            maximum = data.max()
            # 创建MinMax01归一化器并转换数据
        scaler = MinMax01Scaler(minimum, maximum)
        data = scaler.transform(data)
        print('Normalize the dataset by MinMax01 Normalization')
    elif normalizer == 'max11':#归一化到-1~1之间
        if column_wise:
            minimum = data.min(axis=0, keepdims=True)
            maximum = data.max(axis=0, keepdims=True)
        else:
            minimum = data.min()
            maximum = data.max()
        scaler = MinMax11Scaler(minimum, maximum)
        data = scaler.transform(data)
        print('Normalize the dataset by MinMax11 Normalization')
    elif normalizer == 'std':#标准化
        if column_wise:
            mean = data.mean(axis=0, keepdims=True)
            std = data.std(axis=0, keepdims=True)
        else:
            mean = data.mean()
            std = data.std()
        scaler = StandardScaler(mean, std)
        data = scaler.transform(data)
        print('Normalize the dataset by Standard Normalization')
    elif normalizer == 'None':
        scaler = NScaler()
        data = scaler.transform(data)
        print('Does not normalize the dataset')
    else:
        raise ValueError
    return data, scaler

def split_data_by_days(data, val_days, test_days, interval=60):#按天数分割数据集
    '''
    interval 表示数据采集的时间间隔（单位：分钟）。
    '''
    T = int((24*60)/interval)
    test_data = data[-T*test_days:]
    val_data = data[-T*(test_days + val_days): -T*test_days]
    train_data = data[:-T*(test_days + val_days)]
    return train_data, val_data, test_data

def split_data_by_ratio(data, val_ratio, test_ratio):#按比例划分数据集
    data_len = data.shape[0]
    train_data = data[:int(data_len * (1-val_ratio-test_ratio))]
    val_data = data[int(data_len * (1-val_ratio-test_ratio)):int(data_len * (1-test_ratio))]
    test_data = data[int(data_len * (1-test_ratio)):]

    return train_data, val_data, test_data

def data_loader(X, Y, batch_size, shuffle=True, drop_last=True):#将数据集变成dataloader
    TensorFloat = torch.FloatTensor
    X, Y = TensorFloat(X), TensorFloat(Y)
    data = torch.utils.data.TensorDataset(X, Y)
    dataloader = torch.utils.data.DataLoader(data, batch_size=batch_size,
                                             shuffle=shuffle, drop_last=drop_last)
    return dataloader

def Add_Window_Horizon(data, window=3, horizon=1, single=False):#window是样本某段序列的步数，horizon是要预测的步数
    '''
    :param data: shape [B, ...]
    :param window:
    :param horizon:
    :return: X is [B, W, ...], Y is [B, H, ...]
    '''
    length = len(data)
    end_index = length - horizon - window + 1
    X = []      #windows
    Y = []      #horizon
    index = 0
    if single:
        while index < end_index:
            X.append(data[index:index+window])
            Y.append(data[index+window+horizon-1:index+window+horizon])#single=True 输出 Y 形状 (1, N, F)，只预测 t+12 这一刻。
            index = index + 1
    else:
        while index < end_index:
            X.append(data[index:index+window])
            Y.append(data[index+window:index+window+horizon])#single=False 输出 Y 形状 (12, N, F)，从 t+1 到 t+12 都要预测。
            index = index + 1
    X = np.array(X)
    Y = np.array(Y)
    return X, Y

'''
直接根据样本和标签划分数据集，这里会打乱顺序，使得训练集跟测试集不再服从严格的时间先后顺序
好像说这个函数不好，因为
时间序列数据有严格的时间顺序
未来的数据不能出现在训练集中
否则模型会学到"未来"的信息来预测"过去"，这在实际中是不可能的
'''
def split_data(X, Y, val_ratio, test_ratio,shuffle=False):
    data_len = X.shape[0]
    random_indices = np.random.permutation(data_len)
    if shuffle:
        X = X[random_indices, ...]
        Y = Y[random_indices, ...]

    x_tra = X[:int(data_len * (1-val_ratio-test_ratio))]
    x_val = X[int(data_len * (1-val_ratio-test_ratio)):int(data_len * (1-test_ratio))]
    x_test = X[int(data_len * (1-test_ratio)):]

    y_tra = Y[:int(data_len * (1-val_ratio-test_ratio))]
    y_val = Y[int(data_len * (1-val_ratio-test_ratio)):int(data_len * (1-test_ratio))]
    y_test = Y[int(data_len * (1-test_ratio)):]

    return x_tra, y_tra, x_val, y_val, x_test, y_test


def get_dataloader(args, normalizer = 'std', single=False):
    #load raw st dataset
    data = load_st_dataset(args)       # T, N, 1
    #normalize st data
    data, scaler = normalize_dataset(data, normalizer, args.column_wise)
    
    X, Y = Add_Window_Horizon(data, args.lag, args.horizon, single)
    x_tra, y_tra, x_val, y_val, x_test, y_test = split_data(X, Y, args.val_ratio, args.test_ratio)

    args.logger.info(f'Train: {x_tra.shape}, {y_tra.shape}')
    args.logger.info(f'Val: {x_val.shape}, {y_val.shape}')
    args.logger.info(f'Test: {x_test.shape}, {y_test.shape}')
    ##############get dataloader######################
    train_dataloader = data_loader(x_tra, y_tra, args.batch_size, shuffle=True, drop_last=True)
    if len(x_val) == 0:
        val_dataloader = None
    else:
        val_dataloader = data_loader(x_val, y_val, args.batch_size, shuffle=False, drop_last=True)
    test_dataloader = data_loader(x_test, y_test, args.batch_size, shuffle=False, drop_last=False)
    return train_dataloader, val_dataloader, test_dataloader, scaler


def load_pickle(pickle_file):
    try:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f)
    except UnicodeDecodeError as e:
        with open(pickle_file, 'rb') as f:
            pickle_data = pickle.load(f, encoding='latin1')
    except Exception as e:
        print('Unable to load data ', pickle_file, ':', e)
        raise
    return pickle_data


class Graph_loader(object):
    def __init__(self, num_stat, triples, n_neighbor=10):
        super(Graph_loader, self).__init__()
        self.num_stat = num_stat
        self.n_neighbor = n_neighbor
        self.triples = load_pickle(triples)

        self._consKG_()

    def _consKG_(self):
        self.kg = {}
        for e in self.triples:
            h, r, t = e[0], e[1], e[2]
            if h in self.kg:
                self.kg[h].append((r, t))
            else:
                self.kg[h] = [(r, t)]

    def _genA_(self):
        """
        generater adjacent matrix by sampling
        adj_ent[h_idx] = [t1, t2, t3, ....] resample, it's bad.
        """
        self.adj_ent = torch.empty(self.num_stat, self.n_neighbor, dtype=torch.long)
        self.adj_rel = torch.empty(self.num_stat, self.n_neighbor, dtype=torch.long)

        for e in self.kg:
            if len(self.kg[e]) >= self.n_neighbor:
                neighbors = random.sample(self.kg[e], self.n_neighbor)
            else:
                neighbors = random.choices(self.kg[e], k=self.n_neighbor)

            self.adj_ent[e] = torch.LongTensor([t for _, t in neighbors])
            self.adj_rel[e] = torch.LongTensor([r for r, _ in neighbors])
