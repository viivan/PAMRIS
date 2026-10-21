import collections
import csv
import math
import random
import re
import time
import os
import sys
from pathlib import Path

from numpy import dtype

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from .Node import Node
    from .Microservice import Instance, Microservice, Task
    from .Request import Request
    from .Route import dijkstra
    from .User import User
    from .AdvancedAgent import AdvancedAgent
    from .Argument import get_options
except ImportError:
    from original.Node import Node
    from original.Microservice import Instance, Microservice, Task
    from original.Request import Request
    from original.Route import dijkstra
    from original.User import User
    from original.AdvancedAgent import AdvancedAgent
    from original.Argument import get_options

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

seed_value = 1   # 设定随机数种子

np.random.seed(seed_value)
random.seed(seed_value)
os.environ['PYTHONHASHSEED'] = str(seed_value)  # 为了禁止hash随机化，使得实验可复现。

torch.manual_seed(seed_value)     # 为CPU设置随机种子
torch.cuda.manual_seed(seed_value)      # 为当前GPU设置随机种子（只用一块GPU）
torch.cuda.manual_seed_all(seed_value)   # 为所有GPU设置随机种子（多块GPU）

torch.backends.cudnn.deterministic = True


class SP:

    def __init__(self, args):

        # self.args = args  # 注：参数集合

        self.node_number = 16  # 注：部署节点数
        self.nodes = []  # 注：部署节点集合
        self.create_node()  # 注：初始化部署节点
        self.node_features = 96  # 部署节点特征数
        # 节点特征矩阵，表示实例部署情况和实例负载。实例部署，值为实例的1+load；否则为0。初始化为全0，表示未进行任意部署
        self.node_feature_matrix = np.zeros((self.node_number, self.node_features), dtype=np.float32)
        # 注：部署节点的邻接矩阵
        self.adj = np.array([[0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                             [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1],
                             [1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
                             [0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                             [0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1],
                             [0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1],
                             [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1],
                             [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0]])
        # 注：带权重信息（部署节点间的网络延迟，毫秒ms）邻接矩阵
        self.edge_feature_matrix = np.array([[0, 4, 4, 6, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8],
                                             [4, 0, 1e8, 3, 1e8, 10, 1e8, 12, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8],
                                             [4, 1e8, 0, 3, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 10, 12],
                                             [6, 3, 3, 0, 1e8, 1e8, 1e8, 20, 1e8, 1e8, 1e8, 22, 1e8, 1e8, 1e8, 20],
                                             [1e8, 1e8, 1e8, 1e8, 0, 4, 4, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8],
                                             [1e8, 10, 1e8, 1e8, 4, 0, 6, 3, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8],
                                             [1e8, 1e8, 1e8, 1e8, 4, 6, 0, 3, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8],
                                             [1e8, 12, 1e8, 20, 1e8, 3, 3, 0, 1e8, 12, 1e8, 20, 1e8, 1e8, 1e8, 1e8],
                                             [1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 0, 4, 4, 6, 1e8, 1e8, 1e8, 1e8],
                                             [1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 10, 12, 4, 0, 1e8, 3, 1e8, 1e8, 1e8, 1e8],
                                             [1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 4, 1e8, 0, 3, 1e8, 10, 1e8, 12],
                                             [1e8, 1e8, 1e8, 22, 1e8, 1e8, 1e8, 20, 6, 3, 3, 0, 1e8, 1e8, 1e8, 20],
                                             [1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 0, 4, 4, 1e8],
                                             [1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 4, 0, 6, 3],
                                             [1e8, 1e8, 10, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 4, 6, 0, 3],
                                             [1e8, 1e8, 12, 20, 1e8, 1e8, 1e8, 1e8, 1e8, 1e8, 12, 20, 1e8, 3, 3, 0]])

        self.Microservice_number = 8  # 注：系统微服务数
        self.Microservice_Task_number = [3, 5, 3, 3, 3, 2, 2, 3]  # 注：微服务暴露的任务数集合
        self.Microservice_Instance_number = [12, 12, 12, 12, 12, 12, 12, 12]  # 注：系统微服务实例数集合
        self.Microservices = []  # 注：系统微服务集合
        self.create_micro()  # 注：初始化系统微服务

        self.req_number = 7  # 注：系统请求数量
        self.reqs = []  # 注：系统请求集合
        self.create_req()  # 注：初始化系统请求

        # self.request_rate = [1, 3]  # 注：每个时间步的请求率范围

        self.users_per_node = 20  # 注：每个部署节点附近的用户数
        self.Users = []  # 注：系统用户集合
        self.create_user()  # 注：初始化系统用户

        # ===== HCES 层次化协同探索参数 =====
        self.hces_sigma_init = 0.7       # σ_init: 初始噪声基础强度加大以强化前期探索
        self.hces_gamma_global = 0.9999   # γ_global: 全局衰减因子，按"全局步数"衰减，
                                         
                                         
        self.hces_alpha_ema = 0.05       # EMA平滑系数，调大以加速统计量收敛
        self.hces_warmup = 200           # 局部统计预热长度 Tw，按全局步数计
        self.hces_sigma_min = 0.01       # 噪声强度下界
        self.hces_sigma_max = 0.7        # 噪声强度上界
        self.ema_mean = 0.0              # 负载均衡度滑动均值
        self.ema_var = 0.0               # 负载均衡度滑动方差
        self.ema_std = 0.0               # 滑动标准差

        # 注：决策智能体（微服务实例选择）
        self.agent = AdvancedAgent(args)
        self.train_eps_greedy = float(getattr(args, 'train_eps_greedy', 0.0))

        self.my_deploy()  # 注：初始化节点部署情况

    def create_node(self):

        for i in range(self.node_number):
            self.nodes.append(Node(i))

    def create_micro(self):

        # 微服务任务处理时间矩阵
        task_delay = [[468, 389, 337],
                      [324, 345, 445, 68, 455],
                      [253, 149, 325],
                      [385, 456, 460],
                      [389, 353, 43],
                      [437, 49],
                      [136, 171],
                      [430, 280, 34]]

        for i in range(self.Microservice_number):  # 循环创建微服务
            ms = Microservice(i)  # 实例化一个微服务对象用i做标识
            tasks = [Task(ms, j, task_delay[i][j]) for j in range(self.Microservice_Task_number[i])]
            ms.add_task(tasks)
            instances = [Instance(ms, j) for j in range(self.Microservice_Instance_number[i])]
            ms.add_instance(instances)
            self.Microservices.append(ms)

    def mask_update(self, mask):

        # [0, 0, 0, 0, 1, 1, 0, 1]
        mask_update = []

        for m in mask:
            if m == 0:
                mask_update.append([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            else:
                mask_update.append([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        return mask_update

    def create_req(self):

        reqs_delay = [966, 1296, 1277, 1420, 372, 1224, 626]
        deadline_factor = 1.4

        # req0
        req0_ms = [self.Microservices[ms] for ms in [1, 2, 4]]
        req0_task = [self.Microservices[ms].tasks[t] for ms, t in [(1, 0), (2, 0), (4, 0)]]
        req0_adj = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        req0_mask = self.mask_update([0, 1, 1, 0, 1, 0, 0, 0])
        req0 = Request(0, req0_ms, req0_task, req0_adj, req0_ms[0], reqs_delay[0] * deadline_factor, req0_mask)
        self.reqs.append(req0)

        # req1
        req1_ms = [self.Microservices[ms] for ms in [3, 6, 7, 1]]
        req1_task = [self.Microservices[ms].tasks[t] for ms, t in [(3, 0), (6, 0), (7, 0), (1, 1)]]
        req1_adj = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        req1_mask = self.mask_update([0, 1, 0, 1, 0, 0, 1, 1])
        req1 = Request(1, req1_ms, req1_task, req1_adj, req1_ms[0], reqs_delay[1] * deadline_factor, req1_mask)
        self.reqs.append(req1)

        # req2
        req2_ms = [self.Microservices[ms] for ms in [0, 3, 4]]
        req2_task = [self.Microservices[ms].tasks[t] for ms, t in [(0, 0), (3, 1), (4, 1)]]
        req2_adj = req0_adj
        req2_mask = self.mask_update([1, 0, 0, 1, 1, 0, 0, 0])
        req2 = Request(2, req2_ms, req2_task, req2_adj, req2_ms[0], reqs_delay[2] * deadline_factor, req2_mask)
        self.reqs.append(req2)

        # req3
        req3_ms = [self.Microservices[ms] for ms in [0, 1, 2, 5]]
        req3_task = [self.Microservices[ms].tasks[t] for ms, t in [(0, 1), (1, 2), (2, 1), (5, 0)]]
        req3_adj = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        req3_mask = self.mask_update([1, 1, 1, 0, 0, 1, 0, 0])
        req3 = Request(3, req3_ms, req3_task, req3_adj, req3_ms[0], reqs_delay[3] * deadline_factor, req3_mask)
        self.reqs.append(req3)

        # req4
        req4_ms = [self.Microservices[ms] for ms in [5, 4, 7]]
        req4_task = [self.Microservices[ms].tasks[t] for ms, t in [(5, 1), (4, 2), (7, 1)]]
        req4_adj = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        req4_mask = self.mask_update([0, 0, 0, 0, 1, 1, 0, 1])
        req4 = Request(4, req4_ms, req4_task, req4_adj, req4_ms[0], reqs_delay[4] * deadline_factor, req4_mask)
        self.reqs.append(req4)

        # req5
        req5_ms = [self.Microservices[ms] for ms in [0, 1, 2, 3, 7]]
        req5_task = [self.Microservices[ms].tasks[t] for ms, t in [(0, 2), (1, 3), (2, 2), (3, 2), (7, 2)]]
        req5_adj = np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 0, 0]])
        req5_mask = self.mask_update([1, 1, 1, 1, 0, 0, 0, 1])
        req5 = Request(5, req5_ms, req5_task, req5_adj, req5_ms[0], reqs_delay[5] * deadline_factor, req5_mask)
        self.reqs.append(req5)

        # req6
        req6_ms = [self.Microservices[ms] for ms in [1, 6]]
        req6_task = [self.Microservices[ms].tasks[t] for ms, t in [(1, 4), (6, 1)]]
        req6_adj = np.array([[0, 1], [0, 0]])
        req6_mask = self.mask_update([0, 1, 0, 0, 0, 0, 1, 0])
        req6 = Request(6, req6_ms, req6_task, req6_adj, req6_ms[0], reqs_delay[6] * deadline_factor, req6_mask)
        self.reqs.append(req6)

    def create_user(self):

        # 用户access时间
        access_delay = [[1, 6, 3, 3, 6, 6, 3, 5, 2, 4, 3, 5, 1, 1, 3, 3, 6, 4, 1, 4],
                        [1, 1, 2, 5, 3, 3, 6, 1, 3, 6, 2, 1, 3, 1, 3, 4, 3, 4, 4, 2],
                        [2, 1, 6, 2, 4, 2, 5, 2, 2, 3, 6, 1, 5, 1, 2, 4, 5, 3, 4, 3],
                        [1, 6, 1, 6, 2, 2, 4, 1, 5, 4, 3, 6, 2, 2, 3, 2, 2, 5, 1, 4],
                        [1, 1, 3, 6, 5, 6, 1, 6, 5, 3, 2, 2, 4, 2, 2, 3, 4, 2, 2, 6],
                        [5, 6, 5, 1, 3, 1, 1, 6, 4, 2, 3, 5, 2, 2, 6, 6, 1, 6, 1, 6],
                        [5, 6, 6, 6, 2, 2, 4, 3, 5, 5, 2, 6, 4, 4, 5, 1, 3, 2, 3, 6],
                        [2, 2, 5, 2, 2, 1, 6, 5, 5, 5, 5, 6, 3, 1, 6, 2, 3, 3, 1, 3],
                        [2, 1, 2, 2, 2, 1, 4, 5, 3, 1, 5, 3, 6, 4, 1, 5, 1, 2, 4, 2],
                        [3, 6, 1, 1, 6, 1, 3, 2, 5, 2, 1, 6, 4, 1, 1, 5, 1, 2, 2, 6],
                        [2, 2, 5, 5, 3, 3, 3, 5, 1, 4, 6, 3, 5, 4, 1, 1, 2, 3, 4, 4],
                        [6, 4, 1, 4, 4, 3, 1, 3, 2, 3, 2, 1, 2, 6, 4, 5, 3, 5, 3, 5],
                        [4, 5, 3, 6, 2, 5, 6, 6, 2, 6, 5, 3, 1, 4, 4, 5, 6, 3, 6, 4],
                        [5, 4, 5, 1, 1, 2, 4, 6, 6, 3, 4, 2, 6, 2, 1, 5, 3, 5, 6, 2],
                        [4, 3, 5, 5, 2, 2, 3, 1, 5, 4, 6, 6, 4, 1, 4, 4, 2, 3, 4, 6],
                        [4, 1, 4, 4, 3, 5, 4, 5, 4, 1, 1, 4, 3, 4, 2, 6, 2, 2, 4, 1]]

        for i in range(self.node_number):
            for j in range(self.users_per_node):
                u_id = i * self.users_per_node + j
                self.Users.append(User(u_id, self.nodes[i], access_delay[i][j]))

    def deploy_mirco_instance(self, node_id, micro_id, instance_id):

        # 部署实例
        node = self.nodes[node_id]
        micro = self.Microservices[micro_id]
        instance = micro.instances[instance_id]
        node.deploy_instance([instance])

    def my_deploy(self):

        # Ms0
        self.deploy_mirco_instance(0, 0, 0)
        self.deploy_mirco_instance(1, 0, 1)
        self.deploy_mirco_instance(4, 0, 2)
        self.deploy_mirco_instance(6, 0, 3)
        self.deploy_mirco_instance(8, 0, 4)
        self.deploy_mirco_instance(9, 0, 5)
        self.deploy_mirco_instance(10, 0, 6)
        self.deploy_mirco_instance(11, 0, 7)
        self.deploy_mirco_instance(12, 0, 8)
        self.deploy_mirco_instance(13, 0, 9)
        self.deploy_mirco_instance(14, 0, 10)
        self.deploy_mirco_instance(15, 0, 11)
        # Ms1
        self.deploy_mirco_instance(0, 1, 0)
        self.deploy_mirco_instance(1, 1, 1)
        self.deploy_mirco_instance(2, 1, 2)
        self.deploy_mirco_instance(3, 1, 3)
        self.deploy_mirco_instance(4, 1, 4)
        self.deploy_mirco_instance(7, 1, 5)
        self.deploy_mirco_instance(8, 1, 6)
        self.deploy_mirco_instance(9, 1, 7)
        self.deploy_mirco_instance(11, 1, 8)
        self.deploy_mirco_instance(12, 1, 9)
        self.deploy_mirco_instance(13, 1, 10)
        self.deploy_mirco_instance(15, 1, 11)
        # Ms2
        self.deploy_mirco_instance(3, 2, 0)
        self.deploy_mirco_instance(4, 2, 1)
        self.deploy_mirco_instance(5, 2, 2)
        self.deploy_mirco_instance(7, 2, 3)
        self.deploy_mirco_instance(8, 2, 4)
        self.deploy_mirco_instance(9, 2, 5)
        self.deploy_mirco_instance(10, 2, 6)
        self.deploy_mirco_instance(11, 2, 7)
        self.deploy_mirco_instance(12, 2, 8)
        self.deploy_mirco_instance(13, 2, 9)
        self.deploy_mirco_instance(14, 2, 10)
        self.deploy_mirco_instance(15, 2, 11)
        # Ms3
        self.deploy_mirco_instance(0, 3, 0)
        self.deploy_mirco_instance(1, 3, 1)
        self.deploy_mirco_instance(2, 3, 2)
        self.deploy_mirco_instance(3, 3, 3)
        self.deploy_mirco_instance(4, 3, 4)
        self.deploy_mirco_instance(5, 3, 5)
        self.deploy_mirco_instance(7, 3, 6)
        self.deploy_mirco_instance(8, 3, 7)
        self.deploy_mirco_instance(9, 3, 8)
        self.deploy_mirco_instance(10, 3, 9)
        self.deploy_mirco_instance(14, 3, 10)
        self.deploy_mirco_instance(15, 3, 11)
        # Ms4
        self.deploy_mirco_instance(0, 4, 0)
        self.deploy_mirco_instance(1, 4, 1)
        self.deploy_mirco_instance(2, 4, 2)
        self.deploy_mirco_instance(5, 4, 3)
        self.deploy_mirco_instance(6, 4, 4)
        self.deploy_mirco_instance(7, 4, 5)
        self.deploy_mirco_instance(8, 4, 6)
        self.deploy_mirco_instance(10, 4, 7)
        self.deploy_mirco_instance(11, 4, 8)
        self.deploy_mirco_instance(12, 4, 9)
        self.deploy_mirco_instance(14, 4, 10)
        self.deploy_mirco_instance(15, 4, 11)
        # Ms5
        self.deploy_mirco_instance(0, 5, 0)
        self.deploy_mirco_instance(1, 5, 1)
        self.deploy_mirco_instance(2, 5, 2)
        self.deploy_mirco_instance(3, 5, 3)
        self.deploy_mirco_instance(5, 5, 4)
        self.deploy_mirco_instance(6, 5, 5)
        self.deploy_mirco_instance(7, 5, 6)
        self.deploy_mirco_instance(8, 5, 7)
        self.deploy_mirco_instance(10, 5, 8)
        self.deploy_mirco_instance(11, 5, 9)
        self.deploy_mirco_instance(12, 5, 10)
        self.deploy_mirco_instance(14, 5, 11)
        # Ms6
        self.deploy_mirco_instance(0, 6, 0)
        self.deploy_mirco_instance(3, 6, 1)
        self.deploy_mirco_instance(4, 6, 2)
        self.deploy_mirco_instance(6, 6, 3)
        self.deploy_mirco_instance(7, 6, 4)
        self.deploy_mirco_instance(8, 6, 5)
        self.deploy_mirco_instance(9, 6, 6)
        self.deploy_mirco_instance(11, 6, 7)
        self.deploy_mirco_instance(12, 6, 8)
        self.deploy_mirco_instance(13, 6, 9)
        self.deploy_mirco_instance(14, 6, 10)
        self.deploy_mirco_instance(15, 6, 11)
        # Ms7
        self.deploy_mirco_instance(1, 7, 0)
        self.deploy_mirco_instance(2, 7, 1)
        self.deploy_mirco_instance(3, 7, 2)
        self.deploy_mirco_instance(6, 7, 3)
        self.deploy_mirco_instance(7, 7, 4)
        self.deploy_mirco_instance(8, 7, 5)
        self.deploy_mirco_instance(10, 7, 6)
        self.deploy_mirco_instance(11, 7, 7)
        self.deploy_mirco_instance(12, 7, 8)
        self.deploy_mirco_instance(13, 7, 9)
        self.deploy_mirco_instance(14, 7, 10)
        self.deploy_mirco_instance(15, 7, 11)

        self.produce_node_feature_matrix()

        _n = self.node_number
        _D = self.edge_feature_matrix.copy().astype(np.float64)
        _D[_D >= 1e7] = 1e9
        np.fill_diagonal(_D, 0.0)
        for _k in range(_n):
            _D = np.minimum(_D, _D[:, _k:_k + 1] + _D[_k:_k + 1, :])
        self._dist_matrix = _D

    def produce_node_feature_matrix(self):

        # 生成节点特征矩阵
        i = 0
        for ms in self.Microservices:
            for instance in ms.instances:
                self.node_feature_matrix[instance.node.n_id][i] = instance.update_weight_time() + 1
                i += 1

        return self.node_feature_matrix

    def compute_heuristic_action(self, req, user):
        action = [0] * 8
        path = req.produce_route_road(req.begin_ms)[0]
        prev_node_id = user.source.n_id
        D = self._dist_matrix
        for ms in path:
            best_ins, best_key = None, None
            for ins in ms.instances:
                key = (ins.update_weight_time(), D[prev_node_id, ins.node.n_id])
                if best_key is None or key < best_key:
                    best_key, best_ins = key, ins
            action[ms.ms_id] = best_ins.ins_id + 1
            prev_node_id = best_ins.node.n_id
        return action

    def get_state(self):

        # 生成一个随机的用户请求
        req = random.sample(self.reqs, 1)[0]
        user = random.sample(self.Users, 1)[0]

        sp_node_feature_matrix = torch.tensor(self.produce_node_feature_matrix())
        sp_edge_feature_matrix = torch.tensor(self.edge_feature_matrix, dtype=torch.float32)
        sp_adj = torch.tensor(self.adj + np.identity(self.node_number))  # 加自环

        req_node_feature_matrix = torch.tensor(req.produce_req_feature_matrix(), dtype=torch.float32)
        req_adj = torch.tensor(req.adj + np.identity(req.req_ms_number))
        req_mask = torch.tensor(req.mask)

       
        _D = self._dist_matrix
        _uid = user.source.n_id
        _udist = torch.clamp(torch.tensor(_D[_uid], dtype=torch.float32) / 100.0, 0.0, 2.0)
        state = torch.cat([torch.tensor([req.deadline / 3000.0, _uid / 15.0]), _udist])

        return state, (sp_node_feature_matrix, sp_edge_feature_matrix, sp_adj), (req_node_feature_matrix, req_adj, req_mask), req, user

    def compute_balance(self):
        """
        计算系统负载均衡度

        """

        balances = []
        for ms in self.Microservices:
            balance = 0
            mean = sum([instance.update_weight_time() for instance in ms.instances]) / ms.instance_number
            for instance in ms.instances:
                balance += (instance.update_weight_time() - mean) ** 2
            balance = math.sqrt(balance / ms.instance_number)
            balances.append(balance)

        return balances

    def hces_compute_noise(self, episode, balance_sys, time_step):
        # 1. 全局噪声控制：随训练周期指数衰减
        #    按全局步数衰减，避免噪声长期主导训练，
        #    使中后期 σ_global→σ_min，均值Q策略被充分优化
        global_step = episode * 1000 + time_step
        sigma_global = self.hces_sigma_init * (self.hces_gamma_global ** global_step)

        # 2. 局部噪声控制：基于负载情境动态调节
        if global_step >= self.hces_warmup:
            # 更新EMA统计量
            self.ema_mean = self.hces_alpha_ema * balance_sys + (1 - self.hces_alpha_ema) * self.ema_mean
            self.ema_var = self.hces_alpha_ema * (balance_sys - self.ema_mean) ** 2 \
                           + (1 - self.hces_alpha_ema) * self.ema_var
            self.ema_std = math.sqrt(max(self.ema_var, 0.0))

            # 动态阈值
            T_safe = self.ema_mean
            T_danger = self.ema_mean + self.ema_std

            # 三档局部噪声缩放系数
            if balance_sys < T_safe:
                eta_local = 0.5   # 正常状态：减半噪声，避免不必要扰动
            elif balance_sys < T_danger:
                eta_local = 1.0   # 警告状态：保持基础噪声强度
            else:
                eta_local = 2.0   # 危险状态：加倍噪声，激励探索改善负载分布
        else:
            # 预热阶段：仅更新EMA统计量，不启用局部调节
            self.ema_mean = self.hces_alpha_ema * balance_sys + (1 - self.hces_alpha_ema) * self.ema_mean
            self.ema_var = self.hces_alpha_ema * (balance_sys - self.ema_mean) ** 2 \
                           + (1 - self.hces_alpha_ema) * self.ema_var
            eta_local = 1.0

        # 3. 噪声合成
        sigma_final = max(self.hces_sigma_min, min(self.hces_sigma_max, sigma_global * eta_local))

        return sigma_final

    def execute_instance_plan(self, action, req, user):

        valid = []
        for i in range(len(action)):
            if action[i] > 0:
                valid.append(i)

        origin = [ms.ms_id for ms in req.req_ms]
        origin.sort()

        assert valid.__eq__(origin)

        # 执行实例选择计划 action = [0,1,2,0,4,0,0,0]
        access_time = user.access_time
        route_time = 0
        process_time = 0
        path = req.produce_route_road(req.begin_ms)[0]
        user_source = user.source  # 注：用户就近接入的部署服务节点
        pre_ms = path[0]
        pre_task = req.req_task[req.req_ms.index(pre_ms)]
        pre_instance = pre_ms.instances[action[pre_ms.ms_id] - 1]
        pre_node = pre_instance.node
        adj_weight = self.edge_feature_matrix
        part_route_time = dijkstra(adj_weight, user_source.n_id, pre_node.n_id)
        route_time += part_route_time

        for i in range(1, len(path)):
            next_ms = path[i]
            next_task = req.req_task[req.req_ms.index(next_ms)]
            next_instance = next_ms.instances[action[next_ms.ms_id] - 1]
            next_node = next_instance.node
            weight_time = pre_instance.update_weight_time()
            part_process_time = pre_task.execute_time + weight_time
            part_route_time = dijkstra(adj_weight, pre_node.n_id, next_node.n_id)

            process_time += part_process_time
            pre_instance.load_num += 1
            pre_instance.tasks_process_queue.append(pre_task)
            route_time += part_route_time

            if i == len(path) - 1:
                weight_time = next_instance.update_weight_time()
                part_process_time = next_task.execute_time + weight_time
                process_time += part_process_time
                next_instance.load_num += 1
                next_instance.tasks_process_queue.append(next_task)

            pre_ms = next_ms
            pre_task = next_task
            pre_instance = next_instance
            pre_node = next_node

        delay = access_time + process_time + route_time

        return delay

    def environment_reset(self):

        # 清空所有的负载
        for ms in self.Microservices:
            for instance in ms.instances:
                instance.load_num = 0
                instance.tasks_process_queue.clear()
                instance.weight_time = 0

        return self.get_state()

    def environment_update(self, action, req, user, t):
        """
        执行动作并更新环境，返回子奖励

        返回:
        - r_sla:   SLA满足子奖励
        - r_LB:    负载均衡子奖励
        - delay:   端到端响应延迟
        - success: SLA是否满足
        - balance_sys: 当前系统负载均衡度 
        - state_info:  下一状态
        """

        # 动作执行前的系统负载均衡度
        pre_balances = self.compute_balance()
        pre_balance_sys = sum(pre_balances) / len(pre_balances)
        sel_loads = []
        for g in range(8):
            inst_idx = action[g]
            if inst_idx > 0:
                sel_loads.append(self.Microservices[g].instances[inst_idx - 1].update_weight_time())
        if sel_loads:
            all_loads = [ins.update_weight_time() for ms in self.Microservices for ins in ms.instances]
            gmax = max(all_loads)
            r_load = -sum(sel_loads) / (len(sel_loads) * gmax) if gmax > 0 else 0.0
        else:
            r_load = 0.0

        # 执行实例选择计划
        delay = self.execute_instance_plan(action, req, user)
        if delay <= req.deadline:
            r_sla = 1.0
        else:
            r_sla = -1.0
        success = 1 if delay <= req.deadline else 0

        # 动作执行后的系统负载均衡度
        balances = self.compute_balance()
        balance_sys = sum(balances) / len(balances)

        # ===== 负载均衡子奖励 =====
        denom = max(pre_balance_sys, balance_sys)
        if denom > 0:
            r_LB = (pre_balance_sys - balance_sys) / denom
        else:
            r_LB = 0.0

        # 模拟微服务实例完成任务带来的负载下降
        if t > 50:
            for ms in self.Microservices:
                for ins in ms.instances:
                    load_num = ins.load_num
                    r = random.randint(0, load_num)
                    ins.tasks_process_queue = ins.tasks_process_queue[r:]
                    ins.load_num = load_num - r
                    ins.update_weight_time()

        return r_sla, r_LB, r_load, delay, success, balance_sys, self.get_state()

    def train_agent_more(self, episodes, break_point):

        self.agent.load(break_point - 1, load_buffer=False)
        self.train_agent(episodes, break_point)

    def find_latest_checkpoint(self):
        save_dir = os.path.join(os.path.dirname(__file__), 'save')
        if not os.path.exists(save_dir):
            return -1
        max_bp = -1
        for f in os.listdir(save_dir):
            match = re.match(r'DQN_trained_model_(\d+)\.pt', f)
            if not match:
                continue
            bp = int(match.group(1))
            try:
                ckpt = torch.load(os.path.join(save_dir, f), map_location='cpu', weights_only=False)
                if ckpt.get('version') in ('cdps_hces_v1', 'pamris_v1'):
                    max_bp = max(max_bp, bp)
            except Exception:
                continue
        return max_bp

    def resume_train(self, episodes=150, break_episode=5, train_interval=20, fresh_start=True):
        latest_bp = self.find_latest_checkpoint()
        if latest_bp >= 0:
            try:
                print(f'[RESUME] Found checkpoint {latest_bp}, loading and continuing...')
                self.agent.load(latest_bp, load_buffer=False)
                if fresh_start:
                    self.agent.global_episode = 0  # 重置噪声计数器，探索从零开始
                    print('[RESUME] Noise counter reset for fresh exploration.')
                start_bp = latest_bp + 1
            except Exception as e:
                print(f'[RESUME] Checkpoint {latest_bp} load failed ({e}), starting fresh.')
                start_bp = 0
        else:
            print('[RESUME] No checkpoint found, starting fresh training.')
            start_bp = 0
        self.train_agent(episodes, break_point=start_bp,
                         break_episode=break_episode, train_interval=train_interval)

    def train_agent(self, episodes=200, break_point=0, break_episode=5, train_interval=15, verbose=False,
                    lr_decay=0.0):

        time_steps = 1000

        sum_reward_list = []
        train_average_loss_list = []
        average_delay_list = []
        average_balance_list = []
        success_rate_list = []

        for episode in range(episodes):

            n_buf = []  
            self.agent.boltzmann_tau = 1.5
            sum_reward_per_episode = 0
            average_loss_per_episode = 0
            train_count_per_episode = 0
            average_delay_per_episode = 0
            average_balance_per_episode = 0
            success_rate_per_episode = 0

            state, (sp_node, sp_edge, sp_adj), (req_node, req_adj, req_mask), req, user = self.environment_reset()

            for t in range(time_steps):
                if verbose:
                    print('episode {}, interaction with environment in time step {}'.format(episode, t))

                # ===== HCES：层次化协同探索 =====
                # 使用当前负载均衡度计算噪声强度
                # 用 global_episode 而非 for-loop episode，确保续训时噪声连续衰减
                current_balances = self.compute_balance()
                balance_sys = sum(current_balances) / len(current_balances)
                noise_scale = self.hces_compute_noise(self.agent.global_episode, balance_sys, t)
                self.agent.q_net.set_noise_scale(noise_scale)
                self.agent.target_net.set_noise_scale(noise_scale)

                # ===== CDPS + 动作选择 =====
                # use_best_pref=False：训练时执行锦标赛竞争选择偏好（CDPS）
                action, winner_w, winner_idx = self.agent.select_action(
                    state, sp_node, sp_adj, sp_edge, req_node, req_adj, req_mask,
                    preference_lib=self.agent.preference_lib, is_training=True,
                    use_best_pref=False, boltzmann=True, eps_greedy=self.train_eps_greedy
                )
                heuristic_act = self.compute_heuristic_action(req, user)

                # ===== 环境交互，获得子奖励 =====
                r_sla, r_LB, r_load, delay, success, balance_sys, \
                    (next_state, (next_sp_node, _, _),
                     (next_req_node, next_req_adj, next_req_mask), next_req, next_user) = \
                    self.environment_update(action, req, user, t)

                # ===== 加权标量总奖励 =====
                reward = r_sla + 0.4 * r_load + 0.2 * r_LB

                # ===== CDPS偏好库更新=====
                # 赢家偏好得分更新
                if winner_idx is not None:
                    self.agent.preference_lib.update_score(winner_idx, reward)

                # 全局衰减
                self.agent.preference_lib.apply_decay()

                # ===== 存储扩展经验元组=====
                n_step = self.agent.n_step
                n_buf.append((sp_node, sp_edge, sp_adj, req_node, req_adj, state, action, reward,
                              next_sp_node, next_req_node, next_req_adj, next_state, next_req_mask,
                              winner_w.detach().cpu(), torch.tensor(heuristic_act, dtype=torch.long), req.req_id))
                if len(n_buf) >= n_step:
                    s0 = n_buf[0]
                    g = 0.0
                    for i in range(n_step):
                        g += (self.agent.gamma ** i) * n_buf[i][7]
                    sn = n_buf[n_step - 1]
                    transition = (s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6],
                                  torch.tensor([g], dtype=torch.float32),
                                  sn[8], sn[9], sn[10], sn[11], sn[12], s0[13], s0[14], s0[15])
                    self.agent.buffer.push(transition)
                    n_buf.pop(0)
                state, sp_node, req_node, req_adj, req_mask, req, user = (
                    next_state, next_sp_node, next_req_node, next_req_adj, next_req_mask, next_req, next_user)

                sum_reward_per_episode += reward
                average_delay_per_episode += delay
                average_balance_per_episode += balance_sys
                success_rate_per_episode += success

                # ===== Q网络参数更新=====
                # train_interval<=0 表示每个可训练步都执行更新（避免 %0 除零）
                if self.agent.buffer.train_start() and (train_interval <= 0 or t % train_interval == 0):
                    train_count_per_episode += 1
                    if verbose:
                        print('start training, episode {}, train {}'.format(episode, train_count_per_episode))
                    begin_time = time.time()
                    loss = self.agent.train(verbose=verbose)
                    end_time = time.time()
                    if verbose:
                        print('one train, use time:', end_time - begin_time)
                    average_loss_per_episode += loss

            # ===== n 步经验尾部收尾：episode 结束时把不足 n_step 的剩余经验写入回放池 =====
            # 用实际剩余步数构造折扣累计奖励（episode 边界无 done 标志，按 reset 处理）
            while len(n_buf) > 0:
                m = len(n_buf)
                s0 = n_buf[0]
                g = 0.0
                for i in range(m):
                    g += (self.agent.gamma ** i) * n_buf[i][7]
                sn = n_buf[m - 1]
                transition = (s0[0], s0[1], s0[2], s0[3], s0[4], s0[5], s0[6],
                              torch.tensor([g], dtype=torch.float32),
                              sn[8], sn[9], sn[10], sn[11], sn[12], s0[13], s0[14], s0[15])
                self.agent.buffer.push(transition)
                n_buf.pop(0)

            sum_reward_list.append(sum_reward_per_episode)
            if train_count_per_episode != 0:
                average_loss_per_episode /= train_count_per_episode
            train_average_loss_list.append(average_loss_per_episode)
            average_delay_per_episode /= time_steps
            average_delay_list.append(average_delay_per_episode)
            average_balance_per_episode /= time_steps
            average_balance_list.append(average_balance_per_episode)
            success_rate_per_episode /= time_steps
            success_rate_list.append(success_rate_per_episode)

            print('episode {}, reward: {:.4f}, success: {:.4f}, delay: {:.2f}, balance: {:.2f}'.format(
                episode,
                sum_reward_per_episode,
                success_rate_per_episode,
                average_delay_per_episode,
                average_balance_per_episode
            ))

            # 递增全局 episode 计数器，使噪声衰减跨 train_agent 调用保持连续
            self.agent.global_episode += 1

            # 可选的学习率衰减：训练后期以更小步长细调，抑制震荡
            if lr_decay > 0:
                new_lr = self.agent.lr * (lr_decay ** (self.agent.global_episode - 1))
                for pg in self.agent.optimizer.optimizer.param_groups:
                    pg['lr'] = new_lr

            if (episode + 1) % break_episode == 0:
                print('save agent for part training')

                self.agent.save(break_point)

                plt.title('train reward changing per episode {}'.format(break_point))
                plt.xlabel('episodes {}'.format(break_point))
                plt.ylabel('reward {}'.format(break_point))
                plt.plot(range(episode + 1), sum_reward_list)
                result_dir = os.path.join(os.path.dirname(__file__), 'result', 'train')
                os.makedirs(result_dir, exist_ok=True)
                plt.savefig(os.path.join(result_dir, 'reward_changing_train_{}.jpg'.format(break_point)))
                plt.clf()
                csv_path = os.path.join(result_dir, 'train_data_{}.csv'.format(break_point))
                with open(csv_path, 'w', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow(['train episodes: {}'.format(episode + 1)])
                    writer.writerow(['sum reward per episode:'])
                    writer.writerow(sum_reward_list)
                    writer.writerow(['success rate per episode:'])
                    writer.writerow(success_rate_list)
                    writer.writerow(['average delay per episode'])
                    writer.writerow(average_delay_list)
                    writer.writerow(['average balance per episode'])
                    writer.writerow(average_balance_list)
                    writer.writerow(['average loss per episode:'])
                    writer.writerow(train_average_loss_list)
                    writer.writerow(
                        ['================================================================================='])
                break_point += 1

    def test_agent(
            self,
            break_point=None,
            episodes=10,
            mask_skip=False,
    ):

        if break_point is not None:
            self.agent.load(break_point, load_buffer=False)
            print('load trained model')

        episodes = episodes
        time_steps = 1000

        sum_reward_list = []
        average_delay_list = []
        average_balance_list = []
        success_rate_list = []
        request_count = collections.Counter()
        request_success = collections.Counter()
        request_delay = collections.Counter()
        request_balance = collections.Counter()

        # 设为评估模式：噪声网络在测试时不添加噪声
        self.agent.test_setting()

        print('begin test')
        begin_time = time.time()
        for episode in range(episodes):

            sum_reward_per_episode = 0
            average_delay_per_episode = 0
            average_balance_per_episode = 0
            success_rate_per_episode = 0

            state, (sp_node, sp_edge, sp_adj), (req_node, req_adj, req_mask), req, user = self.environment_reset()

            for t in range(time_steps):
                current_req_id = req.req_id
                request_count[current_req_id] += 1
                action, winner_w, _ = self.agent.select_action(
                    state, sp_node, sp_adj, sp_edge, req_node, req_adj, req_mask,
                    preference_lib=self.agent.preference_lib, is_training=False,
                    mask_skip=mask_skip,
                    boltzmann=True,
                )
                (r_sla, r_LB, r_load, delay, success, balance_sys,
                 (next_state, (next_sp_node, _, _),
                  (next_req_node, next_req_adj, next_req_mask), next_req, next_user)) = \
                    self.environment_update(action, req, user, t)

                # 加权奖励
                reward = r_sla + 0.4 * r_load + 0.2 * r_LB

                state, sp_node, req_node, req_adj, req_mask, req, user = (
                    next_state, next_sp_node, next_req_node, next_req_adj, next_req_mask, next_req, next_user)
                sum_reward_per_episode += reward
                average_delay_per_episode += delay
                average_balance_per_episode += balance_sys
                success_rate_per_episode += success
                request_success[current_req_id] += success
                request_delay[current_req_id] += delay
                request_balance[current_req_id] += balance_sys

            sum_reward_list.append(sum_reward_per_episode)
            average_delay_list.append(average_delay_per_episode / time_steps)
            average_balance_list.append(average_balance_per_episode / time_steps)
            success_rate_list.append(success_rate_per_episode / time_steps)

        test_time = time.time() - begin_time
        print('complete test, test time:', test_time)

        # 取episodes轮测试的均值和最值
        mean_reward = sum(sum_reward_list) / episodes
        max_reward = max(sum_reward_list)
        min_reward = min(sum_reward_list)
        mean_success = sum(success_rate_list) / episodes
        max_success = max(success_rate_list)
        min_success = min(success_rate_list)
        mean_delay = sum(average_delay_list) / episodes
        max_delay = max(average_delay_list)
        min_delay = min(average_delay_list)
        mean_balance = sum(average_balance_list) / episodes
        max_balance = max(average_balance_list)
        min_balance = min(average_balance_list)

        plt.title('reward changing per episode (test)')
        plt.xlabel('episodes')
        plt.ylabel('reward')
        plt.plot(range(episodes), sum_reward_list)
        result_dir = os.path.join(os.path.dirname(__file__), 'result', 'test')
        os.makedirs(result_dir, exist_ok=True)
        plt.savefig(os.path.join(result_dir, 'reward_changing_test.jpg'))
        plt.clf()
        csv_path = os.path.join(result_dir, 'test_data.csv')
        with open(csv_path, 'w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['test episodes: {}'.format(episodes)])
            writer.writerow(['checkpoint: {}'.format(break_point)])
            writer.writerow(['inference mode: {}'.format('eval_best_preference')])
            writer.writerow(['request count per id:'])
            writer.writerow([request_count[i] for i in range(self.req_number)])
            writer.writerow(['request success rate per id:'])
            writer.writerow([
                request_success[i] / request_count[i] if request_count[i] else 0
                for i in range(self.req_number)
            ])
            writer.writerow(['request average delay per id:'])
            writer.writerow([
                request_delay[i] / request_count[i] if request_count[i] else 0
                for i in range(self.req_number)
            ])
            writer.writerow(['request average balance per id:'])
            writer.writerow([
                request_balance[i] / request_count[i] if request_count[i] else 0
                for i in range(self.req_number)
            ])
            writer.writerow(['sum reward per episode:'])
            writer.writerow(sum_reward_list)
            writer.writerow(['mean: {}'.format(mean_reward), 'max: {}'.format(max_reward),
                             'min: {}'.format(min_reward)])
            writer.writerow(['success rate per episode:'])
            writer.writerow(success_rate_list)
            writer.writerow(['mean: {}'.format(mean_success), 'max: {}'.format(max_success),
                             'min: {}'.format(min_success)])
            writer.writerow(['average delay per episode:'])
            writer.writerow(average_delay_list)
            writer.writerow(['mean: {}'.format(mean_delay), 'max: {}'.format(max_delay),
                             'min: {}'.format(min_delay)])
            writer.writerow(['average balance per episode:'])
            writer.writerow(average_balance_list)
            writer.writerow(['mean: {}'.format(mean_balance), 'max: {}'.format(max_balance),
                             'min: {}'.format(min_balance)])
            writer.writerow(
                ['================================================================================='])

        return mean_success, mean_delay, mean_balance

    def print_information(self):

        # 注：输出平台详细信息
        print('System Platform Information')
        print('Node number:', self.node_number)
        for node in self.nodes:
            node.print_information()
        print('Microservice number:', self.Microservice_number)
        for microservice in self.Microservices:
            microservice.print_information()
        print('Request number:', self.req_number)
        for req in self.reqs:
            req.print_information()
        print('User number', len(self.Users))
        for user in self.Users:
            user.print_information()


def main():
    print("PAMRIS")
    args = get_options()
    args.augmented_state_dim = args.state_dim + args.preference_dim + 16  # 含16维用户距离
    sp = SP(args)

    ckpt = 29

    sp.agent.boltzmann_tau = args.softmax_tau
    sp.test_agent(
        break_point=ckpt,
        episodes=args.reproduce_episodes,
    )


if __name__ == "__main__":
    main()
