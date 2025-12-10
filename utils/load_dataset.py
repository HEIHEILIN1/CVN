import os
import numpy as np
import pandas as pd
import pickle

def load_st_dataset(args):
    dataset = args.dataset
    pems04_dict={'PeMSD4FLOW':0,'PeMSD4OCCUPANCY':1,'PeMSD4SPEED':2}
    pems08_dict = {'PeMSD8FLOW': 0, 'PeMSD8OCCUPANCY': 1, 'PeMSD8SPEED': 2}
    if dataset in pems04_dict:
        data = np.load('./data/PeMSD4/pems04.npz')
        data = data['data']
        data = data[:,:,pems04_dict[dataset]]

    elif dataset=='PeMSD7':#speed
        data = np.load('./data/PeMSD7/pems07.npz')
        data = data['data']
        data = data[:, :]
        data=np.expand_dims(data, axis=-1)
    elif dataset in pems08_dict:
        data = np.load('./data/PeMSD8/pems08.npz')
        data = data['data']
        data = data[:, :, pems08_dict[dataset]]
    elif dataset=='METR_LA':#下面这两个文件好像没看见有数据集，等有空去github找一下看是不是自己漏了
        df = pd.read_hdf(f"./data/METR_LA/metr-la.h5")
        data = df.to_numpy()
    elif dataset=='PEMS_BAY':
        df = pd.read_hdf(f"./data/PEMS_BAY/pems-bay.h5")
        data = df.to_numpy()
    else:
        raise ValueError
    data = data[:, args.nodes]#args.nodes 就是当前客户端拥有的节点编号列表（前面 eval(...) 拿到的 List[int]）。
    if len(data.shape) == 2:
        data = np.expand_dims(data, axis=-1)#对于 单特征任务（速度/流量/占有率只有一个通道），data 此时是 2-D (T, N)。,下游 STGNN 要求 3-D 输入 (T, N, F)，因此手动在最后加一维：F = 1。

    print('Load %s Dataset shaped: ' % dataset, data.shape, data.max(), data.min(), data.mean(), np.median(data))
    return data
