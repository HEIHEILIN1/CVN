import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
import math


class DiffusionGraphConv(nn.Module):
    """扩散图卷积层"""

    def __init__(self, in_features, out_features, K=2):
        """
        Args:
            in_features: 输入特征维度
            out_features: 输出特征维度
            K: 扩散步长
        """
        super(DiffusionGraphConv, self).__init__()
        self.K = K
        self.in_features = in_features
        self.out_features = out_features

        # 权重参数: [in_features, out_features, K, 2]
        # 2表示双向扩散（正向和反向）
        self.weight = nn.Parameter(torch.Tensor(in_features, out_features, K, 2))
        self.bias = nn.Parameter(torch.Tensor(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        """初始化参数"""
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x, adj_mx, reverse_adj_mx):#注意这里的矩阵是怎么算的
        """
        Args:
            x: [batch_size, num_nodes, in_features]
            adj_mx: 正向邻接矩阵 [num_nodes, num_nodes]
            reverse_adj_mx: 反向邻接矩阵 [num_nodes, num_nodes]
        Returns:
            output: [batch_size, num_nodes, out_features]
        """
        batch_size, num_nodes, _ = x.shape

        # 初始化输出
        output = torch.zeros(batch_size, num_nodes, self.out_features, device=x.device)

        # 对每个扩散步进行计算
        for k in range(self.K):
            # 计算扩散矩阵的k次幂
            adj_power_k = torch.matrix_power(adj_mx, k + 1)  # [num_nodes, num_nodes]
            reverse_adj_power_k = torch.matrix_power(reverse_adj_mx, k + 1)  # [num_nodes, num_nodes]

            # 获取当前步的权重
            theta_k1 = self.weight[:, :, k, 0]  # [in_features, out_features]
            theta_k2 = self.weight[:, :, k, 1]  # [in_features, out_features]

            # 正向扩散
            '''
            adj_power_k.unsqueeze(0).expand(batch_size, -1, -1)：
            adj_power_k.unsqueeze(0)：将邻接矩阵的形状从[num_nodes, num_nodes]
            扩展为[1, num_nodes, num_nodes]，增加一个批量维度。
            .expand(batch_size, -1, -1)：将邻接矩阵扩展到与批量大小相同的维度，形状变为[
                batch_size, num_nodes, num_nodes]。这样，每个批量中的图都使用相同的邻接矩阵。
            '''
            x_adj = torch.einsum('bnm,bmf->bnf', adj_power_k.unsqueeze(0).expand(batch_size, -1, -1), x)
            output += torch.einsum('bnf,fo->bno', x_adj, theta_k1)

            # 反向扩散
            x_reverse_adj = torch.einsum('bnm,bmf->bnf',
                                         reverse_adj_power_k.unsqueeze(0).expand(batch_size, -1, -1),
                                         x)
            output += torch.einsum('bnf,fo->bno', x_reverse_adj, theta_k2)

        # 添加偏置
        output += self.bias

        return output


class DCGRUCell(nn.Module):
    """扩散卷积GRU单元"""

    def __init__(self, input_dim, hidden_dim, K=2):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            K: 扩散步长
        """
        super(DCGRUCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.K = K

        # 重置门、更新门、候选隐藏状态的扩散卷积层
        self.r_conv = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim, K)
        self.u_conv = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim, K)
        self.c_conv = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim, K)

    def forward(self, x, h, adj_mx, reverse_adj_mx):
        """
        Args:
            x: 当前输入 [batch_size, num_nodes, input_dim]
            h: 上一时刻隐藏状态 [batch_size, num_nodes, hidden_dim]
            adj_mx: 正向邻接矩阵
            reverse_adj_mx: 反向邻接矩阵
        Returns:
            new_h: 新隐藏状态 [batch_size, num_nodes, hidden_dim]
        """
        batch_size, num_nodes, _ = x.shape

        # 拼接输入和隐藏状态
        combined = torch.cat([x, h], dim=-1)  # [batch_size, num_nodes, input_dim + hidden_dim]

        # 计算重置门
        r = torch.sigmoid(self.r_conv(combined, adj_mx, reverse_adj_mx))

        # 计算更新门
        u = torch.sigmoid(self.u_conv(combined, adj_mx, reverse_adj_mx))

        # 计算候选隐藏状态
        combined_c = torch.cat([x, r * h], dim=-1)
        c = torch.tanh(self.c_conv(combined_c, adj_mx, reverse_adj_mx))

        # 计算新隐藏状态
        new_h = u * h + (1 - u) * c

        return new_h


class DCRNNLayer(nn.Module):
    """DCRNN层（多个DCGRU单元堆叠）"""

    def __init__(self, input_dim, hidden_dim, num_layers=2, K=2):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_layers: GRU层数
            K: 扩散步长
        """
        super(DCRNNLayer, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 创建多层DCGRU单元
        self.cells = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                cell_input_dim = input_dim
            else:
                cell_input_dim = hidden_dim
            self.cells.append(DCGRUCell(cell_input_dim, hidden_dim, K))

    def forward(self, x, adj_mx, reverse_adj_mx, h0=None):
        """
        Args:
            x: 输入序列 [seq_len, batch_size, num_nodes, input_dim]
            adj_mx: 正向邻接矩阵
            reverse_adj_mx: 反向邻接矩阵
            h0: 初始隐藏状态 [num_layers, batch_size, num_nodes, hidden_dim]
        Returns:
            outputs: 所有时间步的输出 [seq_len, batch_size, num_nodes, hidden_dim]
            hn: 最后一个时间步的隐藏状态 [num_layers, batch_size, num_nodes, hidden_dim]
        """
        seq_len, batch_size, num_nodes, _ = x.shape

        # 初始化隐藏状态
        if h0 is None:
            h0 = torch.zeros(self.num_layers, batch_size, num_nodes,
                             self.hidden_dim, device=x.device)


        # 存储每层的隐藏状态
        h = h0

        # 存储所有时间步的输出
        outputs = []

        # 按时间步处理序列
        for t in range(seq_len):
            x_t = x[t]  # [batch_size, num_nodes, input_dim]

            # 多层DCGRU的前向传播
            h_next_layers = []
            for layer in range(self.num_layers):
                if layer == 0:
                    h_layer = self.cells[layer](x_t, h[layer], adj_mx, reverse_adj_mx)
                else:
                    h_layer = self.cells[layer](h_next_layers[layer - 1], h[layer], adj_mx, reverse_adj_mx)
                h_next_layers.append(h_layer)

            # 更新隐藏状态
            h = torch.stack(h_next_layers, dim=0)

            # 存储最后一层的输出
            outputs.append(h_next_layers[-1])

        # 堆叠所有时间步的输出
        outputs = torch.stack(outputs, dim=0)  # [seq_len, batch_size, num_nodes, hidden_dim]

        return outputs, h


class DCRNNEncoder(nn.Module):
    """DCRNN编码器"""

    def __init__(self, input_dim, hidden_dim, num_layers=2, K=2):
        super(DCRNNEncoder, self).__init__()
        self.dcrnn_layer = DCRNNLayer(input_dim, hidden_dim, num_layers, K)

    def forward(self, x, adj_mx, reverse_adj_mx, h0=None):
        """
        Args:
            x: 输入序列 [seq_len, batch_size, num_nodes, input_dim]
            adj_mx: 正向邻接矩阵
            reverse_adj_mx: 反向邻接矩阵
            h0: 初始隐藏状态
        Returns:
            outputs: 编码器输出
            hn: 最终隐藏状态
        """
        outputs, hn = self.dcrnn_layer(x, adj_mx, reverse_adj_mx, h0)
        return outputs, hn


class DCRNNDecoder(nn.Module):
    """DCRNN解码器（使用计划采样）"""

    def __init__(self, output_dim, hidden_dim, num_layers=2, K=2, horizon=12):
        """
        Args:
            output_dim: 输出维度
            hidden_dim: 隐藏层维度
            num_layers: 层数
            K: 扩散步长
            horizon: 预测步长
        """
        super(DCRNNDecoder, self).__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        # 解码器DCGRU层
        self.dcrnn_layer = DCRNNLayer(output_dim, hidden_dim, num_layers, K)

        # 输出投影层
        self.projection = nn.Linear(hidden_dim, output_dim)

    def forward(self, encoder_hidden, adj_mx, reverse_adj_mx,
                target=None, teacher_forcing_ratio=0.5):
        """
        Args:
            encoder_hidden: 编码器最终隐藏状态 [num_layers, batch_size, num_nodes, hidden_dim]
            adj_mx: 正向邻接矩阵
            reverse_adj_mx: 反向邻接矩阵
            target: 目标序列 [horizon, batch_size, num_nodes, output_dim]（训练时使用）
            teacher_forcing_ratio: 教师强制比例
        Returns:
            outputs: 预测序列 [horizon, batch_size, num_nodes, output_dim]
        """
        batch_size, num_nodes = encoder_hidden.shape[1], encoder_hidden.shape[2]

        # 初始化解码器输入
        decoder_input = torch.zeros(batch_size, num_nodes, self.output_dim,
                                    device=encoder_hidden.device)

        # 初始化隐藏状态
        h = encoder_hidden

        # 存储预测结果
        outputs = []

        # 解码过程
        for t in range(self.horizon):
            # 通过DCGRU层
            decoder_input = decoder_input.unsqueeze(0)  # [1, batch_size, num_nodes, output_dim]
            _, h = self.dcrnn_layer(decoder_input, adj_mx, reverse_adj_mx, h)

            # 获取最后一层的隐藏状态作为输出
            last_layer_h = h[-1]  # [batch_size, num_nodes, hidden_dim]

            # 通过投影层得到预测
            output = self.projection(last_layer_h)  # [batch_size, num_nodes, output_dim]
            outputs.append(output)

            # 决定下一个输入（计划采样）
            if target is not None and torch.rand(1).item() < teacher_forcing_ratio:
                # 使用真实值作为下一个输入
                decoder_input = target[t]
            else:
                # 使用预测值作为下一个输入
                decoder_input = output

        # 堆叠所有时间步的输出
        outputs = torch.stack(outputs, dim=0)  # [horizon, batch_size, num_nodes, output_dim]

        return outputs


class DCRNN(nn.Module):
    """完整的DCRNN模型（编码器-解码器架构）"""

    def __init__(self, input_dim, output_dim, hidden_dim=64, num_layers=2,
                 K=2, horizon=12, use_curriculum_learning=True):
        """
        Args:
            input_dim: 输入特征维度
            output_dim: 输出特征维度
            hidden_dim: 隐藏层维度
            num_layers: RNN层数
            K: 扩散步长
            horizon: 预测步长
            use_curriculum_learning: 是否使用课程学习
        """
        super(DCRNN, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.use_curriculum_learning = use_curriculum_learning

        # 编码器
        self.encoder = DCRNNEncoder(input_dim, hidden_dim, num_layers, K)

        # 解码器
        self.decoder = DCRNNDecoder(output_dim, hidden_dim, num_layers, K, horizon)

    def forward(self, source, adj_mx, target=None,
                teacher_forcing_ratio=0.5):
        """
        Args:
            source: 输入序列 [seq_len, batch_size, num_nodes, input_dim]
            adj_mx: 正向邻接矩阵
            reverse_adj_mx: 反向邻接矩阵
            target: 目标序列 [horizon, batch_size, num_nodes, output_dim]
            teacher_forcing_ratio: 教师强制比例
        Returns:
            outputs: 预测序列 [horizon, batch_size, num_nodes, output_dim]
        """
        adj_mx = adj_mx.to(source.device)
        adj_mx,reverse_adj_mx=self.build_spatial_matrix(adj_mx)
        # 编码器
        _, encoder_hidden = self.encoder(source, adj_mx, reverse_adj_mx)
        # 解码器
        outputs = self.decoder(encoder_hidden, adj_mx, reverse_adj_mx,
                               target, teacher_forcing_ratio)
        return outputs

    def predict(self, source, adj_mx, reverse_adj_mx):
        """预测模式（不使用教师强制）"""
        return self.forward(source, adj_mx, reverse_adj_mx, teacher_forcing_ratio=0)

    @staticmethod
    def calculate_normalized_laplacian(adj):
        """计算归一化拉普拉斯矩阵"""
        adj = torch.tensor(adj, dtype=torch.float32)
        n = adj.shape[0]

        # 计算度矩阵
        d = torch.sum(adj, dim=1)

        # 避免除以零
        d = torch.where(d == 0, torch.ones_like(d), d)

        # 计算归一化拉普拉斯矩阵
        d_inv_sqrt = torch.diag(1.0 / torch.sqrt(d))
        laplacian = torch.eye(n) - torch.mm(torch.mm(d_inv_sqrt, adj), d_inv_sqrt)

        return laplacian


    def calculate_scaled_laplacian(self,adj):
        """计算缩放拉普拉斯矩阵（用于ChebNet）"""
        laplacian = self.calculate_normalized_laplacian(adj)

        # 计算最大特征值
        lambda_max = torch.linalg.eigvalsh(laplacian).max().real

        # 缩放拉普拉斯矩阵
        scaled_laplacian = (2. / lambda_max) * laplacian - torch.eye(adj.shape[0])

        return scaled_laplacian

    @staticmethod
    def build_spatial_matrix(adj_mx):
        """构建空间矩阵（正向和反向）"""
        # adj_mx = torch.tensor(adj_mx, dtype=torch.float32)
        # 计算度矩阵
        out_degree = torch.sum(adj_mx, dim=1)
        in_degree = torch.sum(adj_mx, dim=0)

        # 避免除以零
        out_degree = torch.where(out_degree == 0, torch.ones_like(out_degree), out_degree)
        in_degree = torch.where(in_degree == 0, torch.ones_like(in_degree), in_degree)

        # 计算归一化邻接矩阵
        D_out_inv = torch.diag(1.0 / out_degree)
        D_in_inv = torch.diag(1.0 / in_degree)

        adj_normalized = torch.mm(D_out_inv, adj_mx)  # 正向
        adj_reverse_normalized = torch.mm(D_in_inv, adj_mx.t())  # 反向

        return adj_normalized, adj_reverse_normalized




# ==================== 使用示例 ====================

def main():
    # 设置参数
    num_nodes = 207  # METR-LA数据集节点数
    seq_len = 12
    horizon = 12
    batch_size = 32
    input_dim = 2  # 速度和流量
    output_dim = 1  # 预测速度

    # 创建随机邻接矩阵（示例）
    adj_mx = torch.rand(num_nodes, num_nodes)
    adj_mx = (adj_mx > 0.5).float()  # 二值化
    # torch.fill_diagonal_(adj_mx, 0)  # 移除自环

    # 构建空间矩阵
    # adj_normalized, adj_reverse_normalized = build_spatial_matrix(adj_mx)

    # 创建模型
    model = DCRNN(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=64,
        num_layers=2,
        K=2,
        horizon=horizon,
        use_curriculum_learning=True
    )

    # 创建输入数据
    source = torch.randn(seq_len, batch_size, num_nodes, input_dim)
    target = torch.randn(horizon, batch_size, num_nodes, output_dim)

    # 前向传播
    outputs = model(source, adj_mx, target, teacher_forcing_ratio=0.5)

    print(f"输入形状: {source.shape}")
    print(f"输出形状: {outputs.shape}")
    print(f"预测序列长度: {outputs.shape[0]}")

    # 计算损失
    criterion = nn.MSELoss()
    loss = criterion(outputs, target)
    print(f"MSE Loss: {loss.item():.4f}")


if __name__ == "__main__":
    main()


