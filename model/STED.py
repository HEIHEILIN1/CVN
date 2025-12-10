import torch
from torch import nn
from torch_geometric.utils import dense_to_sparse
# 使用示例
from torch_geometric_temporal.nn import (A3TGCN)


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dense_to_sparse, add_remaining_self_loops

class A3TGCN(nn.Module):
    def __init__(self, in_channels, out_channels, periods):
        super(A3TGCN, self).__init__()
        self._base_tgcn = nn.Linear(in_channels, out_channels)
        self.periods = periods

    def forward(self, x, edge_index, edge_weight):
        # 示例：简单地对每个时间步的节点特征进行线性变换
        x = self._base_tgcn(x)
        return x

class SpatioTemporalEncoderDecoder(nn.Module):
    def __init__(self, node_features, hidden_dim, output_len):
        super().__init__()

        # Encoder: 时空图卷积网络
        self.encoder = A3TGCN(
            in_channels=node_features,
            out_channels=hidden_dim,
            periods=12,  # 时间窗口
        )

        # Decoder: 用于预测
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, output_len * node_features)
        )

    def forward(self, x, adj_mx):
        # x: [batch, seq_len, nodes, features]
        # adj_mx: [nodes, nodes] or [batch, nodes, nodes]

        # 将邻接矩阵转换为稀疏表示
        if adj_mx.dim() == 2:
            adj_mx = adj_mx.unsqueeze(0)  # [1, nodes, nodes]
        edge_index, edge_weight = dense_to_sparse(adj_mx)

        # 扩展 edge_index 和 edge_weight 以匹配批次大小
        batch_size = x.size(0)
        edge_index = edge_index.repeat(batch_size, 1)  # [batch * edges, 2]
        edge_weight = edge_weight.repeat(batch_size)  # [batch * edges]

        # 调整 edge_index 的形状以匹配批次大小
        edge_index = edge_index.view(batch_size, -1, 2)  # [batch, edges, 2]

        # 将 edge_index 和 edge_weight 转换为一维张量
        edge_index = edge_index.transpose(1, 2).reshape(-1, 2)  # [batch * edges, 2]
        edge_weight = edge_weight.view(-1)  # [batch * edges]



        encoded = self.encoder(x, edge_index, edge_weight)
        decoded = self.decoder(encoded)
        return decoded

if __name__ == '__main__':
    x = torch.rand((6, 12, 28, 2), dtype=torch.float32)
    adj_mx = torch.randint(0, 2, (28, 28)).float()

    model = SpatioTemporalEncoderDecoder(node_features=2, hidden_dim=4, output_len=12)
    print(model(x, adj_mx))