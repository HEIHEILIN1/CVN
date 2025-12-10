import pickle
import zlib
from collections import OrderedDict

import lz4
import torch
import math
import os
import time
import copy
import numpy as np
from utils.logger import get_logger
from utils.metrics import All_Metrics


class Trainer(object):
    def __init__(self, model, loss, optimizer, train_loader, val_loader, test_loader,
                 scaler, args, graph_loader, lr_scheduler=None, ct_factor=0.3):
        super(Trainer, self).__init__()
        self.model = model
        self.loss = loss
        # self.time_loss = torch.nn.MSELoss().to(args.device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.train_num_batch = len(train_loader)
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.graph_loader = graph_loader
        self.scaler = scaler
        self.a = ct_factor
        self.args = args
        self.lr_scheduler = lr_scheduler
        if val_loader != None:
            self.val_per_epoch = len(val_loader)
        self.best_path = os.path.join(self.args.log_dir, 'best_model.pth')
        self.loss_figure_path = os.path.join(self.args.log_dir, 'loss.png')
        #log
        if os.path.isdir(args.log_dir) == False and not args.debug:
            os.makedirs(args.log_dir, exist_ok=True)
        self.logger = get_logger(args.log_dir, name=args.model, debug=args.debug)
        self.logger.info('Experiment log path in: {}'.format(args.log_dir))
        self.logger.info(args)
    

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        # do neighbors sampling

        for iter, inputs in enumerate(self.train_loader):
            if self.args.time_embedding and self.args.od_flag:
                X, X_TIME, Y, Y_TIME, OD, DO = inputs
                X_TIME = X_TIME.to(self.args.device)
                Y_TIME = Y_TIME.to(self.args.device)
                OD = OD.to(self.args.device)
                DO = DO.to(self.args.device)
            elif self.args.time_embedding and self.args.constrative_time:
                X, X_TIME, Y, Y_TIME, Cons_time = inputs
                X_TIME = X_TIME.to(self.args.device)
                Y_TIME = Y_TIME.to(self.args.device)
                Cons_time = Cons_time.to(self.args.device)
            elif self.args.time_embedding:
                X, X_TIME, Y, Y_TIME = inputs
                X_TIME = X_TIME.to(self.args.device)
                Y_TIME = Y_TIME.to(self.args.device)
            else:
                X, Y = inputs
            X = X[..., :self.args.input_dim].to(self.args.device) # make sure dimension
            Y = Y[..., :self.args.output_dim].to(self.args.device)
            self.optimizer.zero_grad()

            if self.args.time_embedding and self.args.node_mode=="kgc":
                # each iter do sample
                self.graph_loader._genA_()
                adj_ent, adj_rel = self.graph_loader.adj_ent.to(X.device), self.graph_loader.adj_rel.to(X.device)
                output = self.model((X, X_TIME, Y_TIME, adj_ent, adj_rel)) # 保持数据格式
            elif self.args.time_embedding and self.args.constrative_time:
                output, ratios = self.model((X, X_TIME, Y_TIME, Cons_time))
            elif self.args.time_embedding:
                if self.args.od_flag:
                    output = self.model((X, X_TIME, Y_TIME, OD, DO))
                else:
                    output = self.model((X, X_TIME, Y_TIME))
            else:
                output = self.model(X)

            if self.args.real_value:
                output = self.scaler.inverse_transform(output) 
                Y = self.scaler.inverse_transform(Y)

            loss = self.loss(output, Y)
            # constrative time loss
            if self.args.constrative_time:
                time_loss = (self.loss(ratios[0], ratios[1]) + self.loss(ratios[0], ratios[2]) + self.loss(ratios[2], ratios[1])) / 3.0
                # time_loss = self.loss(ratios[0], ratios[1])
                loss += self.a * time_loss
            loss.backward()

            if self.args.grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
            self.optimizer.step()
            total_loss += loss.item()

            #log information 
            if iter % self.args.log_step == 0: # 抽查某个batch的损失情况
                self.logger.info('Train Epoch {}: {}/{} Loss: {:.6f}'.format(
                    epoch, iter, self.train_num_batch, loss.item()))
        train_epoch_loss = total_loss / self.train_num_batch
        self.logger.info('**********Train Epoch {}: averaged Loss: {:.6f}'.format(epoch, train_epoch_loss))

        #learning rate decay
        if self.args.lr_decay:
            self.lr_scheduler.step()
        return train_epoch_loss


    def val_epoch(self, epoch, val_dataloader):
        self.model.eval()
        total_val_loss = 0
        
        with torch.no_grad():
            for iter, inputs in enumerate(val_dataloader):
                if self.args.time_embedding and self.args.od_flag:
                    X, X_TIME, Y, Y_TIME, OD, DO = inputs
                    X_TIME = X_TIME.to(self.args.device)
                    Y_TIME = Y_TIME.to(self.args.device)
                    OD = OD.to(self.args.device)
                    DO = DO.to(self.args.device)
                elif self.args.time_embedding:
                    X, X_TIME, Y, Y_TIME = inputs
                    X_TIME = X_TIME.to(self.args.device)
                    Y_TIME = Y_TIME.to(self.args.device)
                else:
                    X, Y = inputs
                X = X[..., :self.args.input_dim].to(self.args.device)
                Y = Y[..., :self.args.output_dim].to(self.args.device)

                if self.args.time_embedding and self.args.node_mode=="kgc":
                    adj_ent, adj_rel = self.graph_loader.adj_ent.to(X.device), self.graph_loader.adj_rel.to(X.device)
                    output = self.model((X, X_TIME, Y_TIME, adj_ent, adj_rel)) # 保持数据格式
                elif self.args.time_embedding:
                    if self.args.od_flag:
                        output = self.model((X, X_TIME, Y_TIME, OD, DO))
                    else:
                        output = self.model((X, X_TIME, Y_TIME))
                else:
                    output = self.model(X)

                if self.args.real_value:
                    output = self.scaler.inverse_transform(output)
                    Y = self.scaler.inverse_transform(Y)
                loss = self.loss(output, Y)
                
                if not torch.isnan(loss):
                    total_val_loss += loss.item()
        val_loss = total_val_loss / len(val_dataloader)
        self.logger.info('**********Val Epoch {}: average Loss: {:.6f}'.format(epoch, val_loss))
        return val_loss


    def train(self):
        best_loss = float('inf')
        patient = 0
        train_loss_list = []
        val_loss_list = []
        start_time = time.time()
        for _ in range(self.args.epochs):
            for epoch in range(1, self.args.local_epochs + 1):
                train_epoch_loss = self.train_epoch(epoch)
                # 当val_loader为空，全部数据用于训练
                if self.val_loader is None:
                    val_dataloader = self.test_loader
                else:
                    val_dataloader = self.val_loader
                val_epoch_loss = self.val_epoch(epoch, val_dataloader)
                train_loss_list.append(train_epoch_loss)
                val_loss_list.append(val_epoch_loss)
                if train_epoch_loss > 1e6:
                    self.logger.warning('Gradient explosion detected.')
            training_time = time.time() - start_time
            self.logger.info(
                    "Total training time: {:.4f}min, best loss: {:.6f}".format((training_time / 60), best_loss))
            if self.args.fedavg:
                self.fedavg()
                # 在联邦学习中，每次调用 self.fedavg() 更新模型参数后，重新定义 self.optimizer 是为了确保优化器的状态与模型的最新参数同步。
                # 因为优化器的状态（如动量、梯度平方等）依赖于模型的参数，如果不重新初始化优化器，可能会导致优化器使用旧的状态，从而影响训练效果。
                self.optimizer = torch.optim.Adam(params=self.model.parameters(), lr=self.args.lr_init, eps=1.0e-8,
                                                  weight_decay=0, amsgrad=False)
            if not self.args.debug:
                torch.save(self.model, self.best_path)
                self.logger.info("Saving current model to " + self.best_path)


            # self.val_epoch(self.args.epochs, self.test_loader)
            self.test(self.model, self.args, self.test_loader, self.scaler, self.logger, graph_loader=self.graph_loader)


    def comm_socket(self, msg, device=None):
        self.args.socket.send(msg)
        if device:
            return self.args.socket.recv().to(device)
        else:
            return self.args.socket.recv()
    def fedavg(self):
        print(f"client {self.args.cid} begin to fedavg")
        new_sd = {}
        for module_name, module_params in self.model.state_dict().items():
            # 计算当前参数大小（KB）
            param_kb = module_params.numel() * module_params.element_size() / 1024
            print(f"{module_name}: {param_kb:.2f} KB")
            # print(type(module_params))#tensor
            if module_name == 'node_embeddings':
                module_dict = {module_name: module_params}
            else:
                module_dict = self.comm_socket({module_name: module_params.cpu()})
            new_sd[module_name] = module_dict[module_name].to(next(self.model.parameters()).device)

        self.model.load_state_dict(new_sd)

    def save_checkpoint(self):
        state = {
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.args
        }
        torch.save(state, self.best_path)
        self.logger.info("Saving current best model to " + self.best_path)
    
    @staticmethod
    def test(model, args, data_loader, scaler, logger, path=None, graph_loader=None):
        if path != None:
            check_point = torch.load(path)
            state_dict = check_point['state_dict']
            args = check_point['config']
            model.load_state_dict(state_dict)
            model.to(args.device)
        model.eval()
        y_pred = []
        y_true = []
        with torch.no_grad():
            for iter, inputs in enumerate(data_loader):
                if args.time_embedding and args.od_flag:
                    X, X_TIME, Y, Y_TIME, OD, DO = inputs
                    X_TIME = X_TIME.to(args.device)
                    Y_TIME = Y_TIME.to(args.device)
                    OD = OD.to(args.device)
                    DO = DO.to(args.device)
                elif args.time_embedding:
                    X, X_TIME, Y, Y_TIME = inputs
                    X_TIME = X_TIME.to(args.device)
                    Y_TIME = Y_TIME.to(args.device)
                else:
                    X, Y = inputs
                
                X = X[..., :args.input_dim].to(args.device)
                Y = Y[..., :args.output_dim].to(args.device)
                
                if args.time_embedding and args.node_mode=="kgc":
                    adj_ent, adj_rel = graph_loader.adj_ent.to(X.device), graph_loader.adj_rel.to(X.device)
                    output = model((X, X_TIME, Y_TIME, adj_ent, adj_rel)) # 保持数据格式
                elif args.time_embedding:
                    if args.od_flag:
                        output = model((X, X_TIME, Y_TIME, OD, DO))
                    else:
                        output = model((X, X_TIME, Y_TIME))
                else:
                    output = model(X)

                y_true.append(Y)
                y_pred.append(output)
        y_true = scaler.inverse_transform(torch.cat(y_true, dim=0))
        if args.real_value:
            y_pred = scaler.inverse_transform(torch.cat(y_pred, dim=0))
        else:
            y_pred = torch.cat(y_pred, dim=0)
            
        y_true, y_pred = y_true[:, ...], y_pred[:, ...]
        np.save(os.path.join(args.log_dir, 'true.npy'), y_true.cpu().numpy())
        np.save(os.path.join(args.log_dir, 'pred.npy'), y_pred.cpu().numpy())
        
        for t in range(y_true.shape[1]):
            mae, rmse, mape, _, _ = All_Metrics(y_pred[:, t, ...], y_true[:, t, ...],
                                                args.mae_thresh, args.mape_thresh)
            logger.info("Horizon {:02d}, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                t + 1, mae, rmse, mape*100))
        mae, rmse, mape, _, _ = All_Metrics(y_pred, y_true, args.mae_thresh, args.mape_thresh)
        logger.info("Average Horizon, MAE: {:.2f}, RMSE: {:.2f}, MAPE: {:.4f}%".format(
                    mae, rmse, mape*100))