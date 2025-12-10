import numpy as np
import pandas as pd
data = np.load('data/PeMSD8/pems08.npz')

print(data['data'].shape)


data1=pd.read_csv('data/PeMSD7/data.csv')
selected_data = data1.iloc[:, 1:]
numpy_array = selected_data.to_numpy()
print(numpy_array.shape)
np.savez('data/PeMSD7/pems07.npz', data=numpy_array)


data2 = np.load('data/PeMSD7/pems07.npz')

print(data2['data'].shape)