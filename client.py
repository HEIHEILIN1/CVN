import csv
import os
import pickle
import sys

import numpy as np
import pandas

from model.BasicTrainer import Trainer
from model.DCRNN import DCRNN
from model.TGCRN import TGCRN
from utils.client_socket import ClientSocket

file_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
print(file_dir)
sys.path.append(file_dir)

import torch
import torch.nn as nn
from utils.dataloader import get_dataloader, Graph_loader
from utils.logger import get_logger
from utils.TrainInits import print_model_parameters, get_memory_usage
from data.dividing import *


DEBUG = 'False'
DEVICE = 'cuda:0'



class Client:
    def __init__(self,args):
        # 如果划分子图了，要处理一下节点数量关系
        args.num_nodes = len(args.nodes)
        self.args=args
        
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"客户端{args.cid}的设备: {self.device}")

        # config log path
        self._log_config()

        #有问题，这里拿到的dataloader是所有节点的，并不是某个客户端的。其实没有问题，load_st_dataset会做处理只拿出每个客户端的数据
        train_loader, val_loader, test_loader, scaler = get_dataloader(self.args,
                                                                       normalizer=args.normalizer,
                                                                       single=False)
        print(next(iter(train_loader))[0].shape)
        #在这里拿出邻接矩阵吧
        distance_file_path = args.data_dir + '/' + 'distance.csv'
        static_adj_mx = self.generate_adj_matrix(distance_file_path, args.nodes)


        self.scaler=scaler
        args.socket = ClientSocket(args.cid, int(args.server_port), int(args.self_port), server_ip=args.server_ip)
        # init model
        if args.model=='TGCRN':
            model = TGCRN(args)
            for p in model.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
                else:
                    nn.init.uniform_(p)
        else:
            model=DCRNN(input_dim=args.input_dim,output_dim=args.output_dim,hidden_dim=args.rnn_units,num_layers=args.num_layers,K=args.K,horizon=args.horizon,use_curriculum_learning=True)
        model = model.to(args.device)
        self.model=model


        # init loss function, optimizer
        loss=self._loss_config()


        optimizer = torch.optim.Adam(params=model.parameters(), lr=args.lr_init, eps=1.0e-8,
                                     weight_decay=0, amsgrad=False)
        # learning rate decay
        lr_scheduler = None
        if args.lr_decay:
            args.logger.info('Applying learning rate decay.')
            lr_decay_steps = [int(i) for i in list(args.lr_decay_step.split(','))]
            lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=optimizer,
                                                                milestones=lr_decay_steps,
                                                                gamma=args.lr_decay_rate)

        # pickle_file_path = args.data_dir + '/' + 'distance.pkl'
        # start training
        # graph_loader=Graph_loader(num_stat=args.num_nodes,triples=pickle_file_path)
        # trainer = Trainer(model, loss, optimizer, train_loader, val_loader, test_loader, scaler,
        #                   args, graph_loader=graph_loader,lr_scheduler=lr_scheduler)

        trainer=Trainer(model, loss, optimizer, train_loader, val_loader, test_loader, scaler,args,static_adj_mx=static_adj_mx,logger=args.logger)
        self.trainer=trainer
        print_model_parameters(model, trainer.logger, only_num=False)

        if args.mode=='train':
            trainer.train()
        else:
            model.load_state_dict(torch.load('../pre-trained/{}.pth'.format(args.dataset)))
            args.logger.info("Load saved model")
            trainer.test(model, trainer.args, test_loader, scaler, trainer.logger)

    @staticmethod
    def generate_adj_matrix(file_path, nodes_list, threshold=0.5):#这里生成的邻接矩阵是不对称的
        df=pandas.read_csv(file_path)
        adj_matrix = np.zeros((len(nodes_list), len(nodes_list)))
        nodes_map={node:index for index,node in enumerate(nodes_list)}#将原来的节点编号映射回0~len(nodes_list)
        for index, row in df.iterrows():
            from_node = int(row['from'])
            to_node = int(row['to'])
            cost = float(row['cost'])
            if from_node not in nodes_list or to_node not in nodes_list:
                continue
            if cost < threshold:# 如果距离小于阈值，则设置为1
                adj_matrix[nodes_map[from_node], nodes_map[to_node]] = 1
            else:
                adj_matrix[nodes_map[from_node], nodes_map[to_node]] = 0  # 否则设置为0
        return torch.from_numpy(adj_matrix).float()



    def _log_config(self):
        args=self.args
        current_dir = os.path.dirname(os.path.realpath(__file__))
        args.log_dir = os.path.join(current_dir, 'log', f"in{args.lag}_out{args.horizon}")

        args.logger = get_logger(self.args, args.log_dir, debug=args.debug)
        args.logger.info('Experiment log path in: {}'.format(args.log_dir))
#        args.logger.info(f"memory_usage: {get_memory_usage('cuda')}")

    def _loss_config(self):
        args=self.args
        if args.loss_func == 'mask_mae':
            from utils.metrics import MAE_torch
            def masked_mae_loss(scaler, mask_value):
                def loss(preds, labels):
                    if scaler:
                        preds = scaler.inverse_transform(preds)
                        labels = scaler.inverse_transform(labels)
                    mae = MAE_torch(pred=preds, true=labels, mask_value=mask_value)
                    return mae

                return loss

            loss = masked_mae_loss(self.scaler, mask_value=0.0)
        elif args.loss_func == 'mae':
            loss = torch.nn.L1Loss().to(args.device)
        elif args.loss_func == 'mse':
            loss = torch.nn.MSELoss().to(args.device)
        elif args.loss_func == 'smae':
            loss = torch.nn.SmoothL1Loss().to(args.device)
        else:
            raise ValueError

        return loss




if __name__ == "__main__":
    pass
    # # sys.argv 是 Python 的「命令行参数列表」，可以理解为 “当你在终端敲入的所有单词” 被按空格切开后存成的列表。
    # DATASET = sys.argv[1]  # PeMSD4 or PeMSD7 or PeMSD8 or METRLA or PEMSBAY
    # del sys.argv[1]
    # MODE = sys.argv[1]  # CTR SGL FED
    # del sys.argv[1]
    # # get configuration
    # config_file = './config/{}.conf'.format(DATASET)
    # # config_file = './config/{}_{}.conf'.format(DATASET, MODE)
    # print('Read configuration file: %s' % (config_file))
    # config = configparser.ConfigParser()
    # config.read(config_file)
    #
    # args = argparse.ArgumentParser(description='arguments')
    #
    # # CTR SGL FED config
    # args.add_argument('--num_clients', default=8, type=int)
    # args.add_argument('--cid', default=8, type=int)
    # args.add_argument('--divide', default="metis", type=str)
    #
    # # FED config
    # args.add_argument('--fedavg', default=False, action='store_true')
    # args.add_argument('--active_mode', default='softmax', choices=['softmax', 'sprtrelu', 'adptpolu'])
    # args.add_argument('--act_k', default=2, type=int)
    # args.add_argument('--local_epochs', default=2, type=int)
    # args.add_argument('-sp', dest='server_port')
    # args.add_argument('-sip', dest='server_ip')
    # args.add_argument('-cp', dest='self_port')
    #
    # args.add_argument('--dataset', default=DATASET, type=str)
    # args.add_argument('--exp_mode', default=MODE, choices=['CTR', 'SGL', 'FED'])
    # # data
    # args.add_argument('--num_nodes', default=config['data']['num_nodes'], type=int)
    # args.add_argument('--lag', default=config['data']['lag'], type=int)
    # args.add_argument('--horizon', default=config['data']['horizon'], type=int)
    # args.add_argument('--val_ratio', default=config['data']['val_ratio'], type=float)
    # args.add_argument('--test_ratio', default=config['data']['test_ratio'], type=float)
    #
    # args.add_argument('--normalizer', default=config['data']['normalizer'], type=str)
    # args.add_argument('--column_wise', default=config['data']['column_wise'], type=eval)
    # # model
    # args.add_argument('--embed_dim', default=config['model']['embed_dim'], type=int)
    # args.add_argument('--rnn_units', default=config['model']['rnn_units'], type=int)
    # args.add_argument('--num_layers', default=config['model']['num_layers'], type=int)
    # # args.add_argument('--mp_num_workers', default=config['model']['mp_num_workers'], type=int)
    # args.add_argument('--accelerate', default=config['model']['accelerate'], type=eval)
    #
    # args.add_argument('--input_dim', default=config['model']['input_dim'], type=int)
    # args.add_argument('--output_dim', default=config['model']['output_dim'], type=int)
    # args.add_argument('--cheb_k', default=config['model']['cheb_order'], type=int)
    # # train
    # args.add_argument('--batch_size', default=config['train']['batch_size'], type=int)
    # args.add_argument('--epochs', default=config['train']['epochs'], type=int)
    # args.add_argument('--lr_init', default=config['train']['lr_init'], type=float)
    # args.add_argument('--num_runs', default=config['train']['num_runs'], type=int)
    #
    # args.add_argument('--loss_func', default=config['train']['loss_func'], type=str)
    # args.add_argument('--seed', default=config['train']['seed'], type=int)
    # args.add_argument('--lr_decay', default=config['train']['lr_decay'], type=eval)
    # args.add_argument('--lr_decay_rate', default=config['train']['lr_decay_rate'], type=float)
    # args.add_argument('--lr_decay_step', default=config['train']['lr_decay_step'], type=str)
    # args.add_argument('--early_stop', default=config['train']['early_stop'], type=eval)
    # args.add_argument('--early_stop_patience', default=config['train']['early_stop_patience'], type=int)
    # args.add_argument('--grad_norm', default=config['train']['grad_norm'], type=eval)
    # args.add_argument('--max_grad_norm', default=config['train']['max_grad_norm'], type=int)
    # args.add_argument('--real_value', default=config['train']['real_value'], type=eval,
    #                   help='use real value for loss calculation')
    # # test
    # args.add_argument('--mae_thresh', default=config['test']['mae_thresh'], type=eval)
    # args.add_argument('--mape_thresh', default=config['test']['mape_thresh'], type=float)
    # # log
    # args.add_argument('--log_dir', default='./', type=str)
    # args.add_argument('--log_step', default=config['log']['log_step'], type=int)
    # args.add_argument('--plot', default=config['log']['plot'], type=eval)
    # # static
    # args.add_argument('--mode', default='train', type=str)
    # args.add_argument('--device', default=DEVICE, type=str, help='indices of GPUs')
    # args.add_argument('--debug', default=DEBUG, type=eval)
    # args.add_argument('--cuda', default=True, type=bool)
    # args = args.parse_args()
    #
    # args.socket = ClientSocket(int(args.cid), int(args.server_port), int(args.self_port), server_ip=args.server_ip)
    #
    # init_seed(args.seed)
    # if torch.cuda.is_available():
    #     torch.cuda.set_device(int(args.device[5]))
    # else:
    #     args.device = 'cpu'
    #
    # args.nodes_per = eval(f"{DATASET}_{args.num_clients}p_{args.divide}")
    # args.nodes = args.nodes_per[args.cid - 1]
    # args.num_nodes = len(args.nodes)
    #
    # # config log path
    # current_time = datetime.now().strftime('%Y%m%d%H%M%S')
    # current_dir = os.path.dirname(os.path.realpath(__file__))
    #
    # args.log_dir = os.path.join(current_dir, 'log', f"in{args.lag}_out{args.horizon}")
    #
    # args.logger = get_logger(args, args.log_dir, debug=args.debug)
    # args.logger.info('Experiment log path in: {}'.format(args.log_dir))


