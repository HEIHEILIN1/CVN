import pickle
import zlib

import lz4
import ray

from utils.logger import get_logger
from utils.server_socket import ServerSocket
import argparse
import time
import copy
import torch
import collections

def FedAvg(w):
    w_avg = copy.deepcopy(w[0])
    for k in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[k] += w[i][k]
        w_avg[k] = torch.div(w_avg[k], len(w))
    return w_avg

class Server:
    def __init__(self, n_clients, port, ip):
        self.logger = get_logger(None, None, debug=True)
        print("Server have been started...")
        self.socket = ServerSocket(n_clients, port, ip)
        while True:
            rcvd_msgs = self.socket.recv()
            print("服务端收到全部客户端信息")
            # rcvd_msgs=[pickle.loads(msg) for msg in rcvd_msgs]#问题出现在这里，无论我是解压缩还是loads，都出现阻塞好像
            # print("成功load")
            print("type(rcvd_msgs[0]):",type(rcvd_msgs[0]))

            if rcvd_msgs:
                if type(rcvd_msgs[0]) == collections.OrderedDict or type(rcvd_msgs[0]) == dict:
                    # for key, value in rcvd_msgs[0].items():
                    #     print(f"参数 '{key}' 的类型: {type(value)}")
                    print("参数聚合")
                    # 聚合模型参数
                    aggregated_params = FedAvg(rcvd_msgs)
                    print(f"聚合{rcvd_msgs[0].keys()}完成，回发参数")
                    self.socket.send(aggregated_params)
                else:
                    # 对其他类型的数据进行处理
                    print("其他类型数据聚合")
                    result = sum(rcvd_msgs)
                    self.socket.send(result)
            else:
                print("服务器关闭！！！")
                # print("[SERVER RECVED NONE]")
                self.socket.close()
                break

if __name__ == "__main__":
    #下面只是为了调试用的
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_clients',default=8)
    parser.add_argument('--server_port',default='50017')
    parser.add_argument('--server_ip',default='127.0.0.1')
    args = parser.parse_args()



    server = Server(n_clients=int(args.num_clients), port=int(args.server_port), ip=args.server_ip)