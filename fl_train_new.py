import argparse
import csv
import os
import pickle
import random
import ray
import torch
from client import Client
from server import Server
from utils.logger import get_logger


def csv_to_pickle(csv_file_path, pickle_file_path):
    """
    将CSV文件转换为Pickle文件，CSV需包含'from', 'to', 'cost'列

    参数:
        csv_file_path: 输入CSV文件路径
        pickle_file_path: 输出Pickle文件路径
    """
    # 1. 验证CSV文件存在

    triples = []
    with open(csv_file_path, mode='r', newline='', encoding='utf-8') as file:
        reader = csv.DictReader(file)

        # 验证必要列存在
        required_columns = {'from', 'to', 'cost'}

        # 读取数据
        for i, row in enumerate(reader, 1):
            head = int(row['from'])
            tail = int(row['to'])
            cost = float(row['cost'])
            triples.append((head, cost, tail))

    os.makedirs(os.path.dirname(pickle_file_path), exist_ok=True)

    with open(pickle_file_path, 'wb') as pickle_file:
        pickle.dump(triples, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)




def parse_args():
    parser = argparse.ArgumentParser()
    # running config
    parser.add_argument('--num_clients', default=8, type=int, help='客户端数量')
    parser.add_argument('--model', default="DCRNN", type=str, help='模型名称')
    parser.add_argument('--dataset', default='PeMSD7', type=str, help='数据集名称')

    parser.add_argument('--server_port', default=50018, type=int, help='服务器端口号')
    parser.add_argument('--server_ip', default='127.0.0.1', type=str, help='服务器IP地址')
    parser.add_argument('--mode', default='train', type=str, help='模式 (train 或 test)')
    # train config
    parser.add_argument('--data_dir', default='data/PeMSD7', type=str)
    parser.add_argument('--distance_file', default='distance.csv', type=str)
    parser.add_argument('--loss_func', default='mae', type=str)

    parser.add_argument('--debug', action='store_true', help='Debug mode')
    parser.add_argument('--lr_init', default=0.003, type=float, help='初始学习率')
    parser.add_argument('--num_nodes', type=int, default=228, help='图中节点的数量')
    parser.add_argument('--nodes', help='每个客户端拥有的节点编号列表')

    parser.add_argument('--input_dim', type=int, default=1, help='输入特征的维度')
    parser.add_argument('--time_dim', type=int, default=10, help='时间嵌入的维度')
    parser.add_argument('--rnn_units', type=int, default=64, help='RNN隐藏状态的维度')
    parser.add_argument('--output_dim', type=int, default=1, help='模型输出的特征维度')
    parser.add_argument('--K', type=int, default=2, help='DCRNN扩散的K值')
    parser.add_argument('--lag', type=int, default=12, help='Input sequence length')
    parser.add_argument('--horizon', type=int, default=12, help='预测未来的时间步长')
    parser.add_argument('--num_layers', type=int, default=2, help='编码器和解码器的层数')
    parser.add_argument('--embed_dim', type=int, default=2, help='节点嵌入的维度')
    parser.add_argument('--cheb_k', type=int, default=1, help='Chebyshev多项式的阶数，用于图卷积操作')

    # 模型功能相关参数
    parser.add_argument('--graph_direction', type=str, default="symm", choices=["symm", "asym"],
                        help='图的方向性，"symm"表示对称，"asym"表示非对称')
    parser.add_argument('--od_flag', action='store_true', help='是否启用OD（起点-终点）信息')
    parser.add_argument('--time_station', action='store_true', help='是否启用时间站点功能')
    parser.add_argument('--period', action='store_true', help='是否启用周期性特征')
    parser.add_argument('--Seq_Dec', action='store_true', help='是否使用序列解码器（而不是单步解码器）')
    parser.add_argument('--time_embedding', action='store_true', help='是否启用时间嵌入')
    parser.add_argument('--constrative_time', action='store_true', help='是否启用时间对比学习')

    # 训练和数据相关参数
    parser.add_argument('--num_time', type=int, default=24, help='时间嵌入的总类别数（例如一天中的小时数）')
    parser.add_argument('--batch_size', type=int, default=64, help='训练时的批次大小')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='训练时的学习率')
    parser.add_argument('--epochs', type=int, default=50, help='训练的总轮数')
    parser.add_argument('--local_epochs', type=int, default=2, help='本地每次训练迭代的epoch')
    parser.add_argument('--normalizer', type=str, default='std', help='归一化')
    parser.add_argument('--column_wise', action='store_true', help='Whether to normalize column-wise')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--k', type=int, default=5, help='Value of k')
    parser.add_argument('--all', type=int, default=5, help='Value of all')
    parser.add_argument('--train_number', type=int, default=4, help='Value of train_number')

    parser.add_argument('--num_runs', type=int, default=1, help='Number of runs')

    # [test] 参数
    parser.add_argument('--mae_thresh', type=float, default=None, help='MAE threshold (None if not used)')
    parser.add_argument('--mape_thresh', type=float, default=0.0, help='MAPE threshold')

    # [log] 参数
    parser.add_argument('--log_step', type=int, default=20, help='Log step interval')
    parser.add_argument('--plot', action='store_true', help='Enable plotting (default: False)')

    # 日志和保存相关参数
    parser.add_argument('--log_dir', type=str, default=None, help='日志保存目录')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='模型检查点保存目录')
    parser.add_argument('--model_name', type=str, default='tgcrn_model', help='保存和日志记录时使用的模型名称')

    # 其他参数
    parser.add_argument('--seed', type=int, default=12, help='随机种子，用于确保结果的可重复性')
    parser.add_argument('--device', type=str, default='cuda:0', choices=['cuda:0', 'cpu'],
                        help='训练时使用的设备（cuda或cpu）')

    parser.add_argument('--fedavg', default=True, action='store_true')
    parser.add_argument('--active_mode', default='softmax', choices=['softmax'])
    parser.add_argument('--act_k', default=2, type=int)
    parser.add_argument('-sp', dest='server_port')
    parser.add_argument('-sip', dest='server_ip')
    parser.add_argument('-cp', dest='self_port')
    parser.add_argument('--exp_mode', default='FED', choices=['CTR', 'SGL', 'FED'])
    parser.add_argument('--divide', default="metis", type=str)

    # 补充配置文件中的缺失参数
    parser.add_argument('--mp_num_workers', type=int, default=8, help='多进程数据加载的工作进程数')
    parser.add_argument('--accelerate', action='store_true', default=True, help='是否启用加速')
    parser.add_argument('--lr_decay', action='store_true', default=False, help='是否启用学习率衰减')
    parser.add_argument('--lr_decay_rate', type=float, default=0.3, help='学习率衰减率')
    parser.add_argument('--lr_decay_step', type=str, default='5,20,40,70', help='学习率衰减的epoch步数，逗号分隔')
    parser.add_argument('--early_stop', action='store_true', default=False, help='是否启用早停')
    parser.add_argument('--early_stop_patience', type=int, default=15, help='早停的耐心值')
    parser.add_argument('--grad_norm', action='store_true', default=False, help='是否启用梯度裁剪')
    parser.add_argument('--max_grad_norm', type=float, default=5.0, help='梯度裁剪的最大范数')
    parser.add_argument('--real_value', action='store_true', default=True, help='是否使用真实值进行评估')

    args = parser.parse_args()

    return args

@ray.remote
def run_server(num_clients, server_port, server_ip):
    print("开始启动服务器")
    server=Server(num_clients,server_port,server_ip)

@ray.remote
def run_client(args):
    print(f"开始启动客户端{args.cid}")
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 为客户端指定GPU 0
    client=Client(args)



if __name__ == '__main__':
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.__version__: {torch.__version__}")
    print(f"torch.version.cuda: {torch.version.cuda if hasattr(torch.version, 'cuda') else 'N/A'}")

    args = parse_args()
    ray.init(num_gpus=1)

    # 启动服务器
    server = run_server.remote(args.num_clients, args.server_port, args.server_ip)
    #将距离文件改写成pkl三元组格式
    pickle_file_path = args.data_dir + '/' + 'distance.pkl'
    csv_to_pickle(args.data_dir + '/' + args.distance_file, pickle_file_path)
    # 读取划分子图列表
    with open(args.data_dir + "/metis_data.pkl", 'rb') as f:
        subgraph_dict = pickle.load(f)
    subgraph_list = subgraph_dict[f"{args.dataset}_{args.num_clients}p_metis"]
    # 启动客户端
    clients = []
    for i in range(1, args.num_clients + 1):  # 客户端编号从1开始
        client_port = random.randint(20000, 60000)
        args.self_port = client_port
        args.cid = i
        args.nodes = subgraph_list[i - 1]
        client = run_client.remote(args)
        clients.append(client)

    # 等待所有客户端完成
    ray.get([client for client in clients])

    # 服务器通常是一个长期运行的进程，不需要在这里等待
    # 如果需要，可以在这里调用服务器的某个方法来确保它已经启动
    # 例如：ray.get(server.some_method.remote())
    ray.shutdown()


