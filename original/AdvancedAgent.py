import numpy as np
import torch
import random
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import os
try:
    from .EGAT import EGAT
    from .GAT import GAT
    from .NoisyNet import NoisyLinear
    from .Memory import Memory
    from .PCGrad import PCGrad
    from .tournament_preference import PreferenceLibrary
except ImportError:
    from original.EGAT import EGAT
    from original.GAT import GAT
    from original.NoisyNet import NoisyLinear
    from original.Memory import Memory
    from original.PCGrad import PCGrad
    from original.tournament_preference import PreferenceLibrary

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class AdvancedDQN(nn.Module):

    def __init__(self, args):
        super().__init__()

        self.state_dim = args.state_dim
        self.preference_dim = args.preference_dim
        # +16: state 张量含 16 维用户源节点到各部署节点的 Floyd 距离
        self.augmented_state_dim = self.state_dim + self.preference_dim + 16
        self.value_in_dim = self.augmented_state_dim + args.sp_node_features
        self.inst_per_group = max(args.action_dim_list) - 1  # 每组实例数（动作0为跳过）
        self.action_group = len(args.action_dim_list)
        self.adv_in_dim = self.augmented_state_dim + self.inst_per_group * 2 + self.action_group
        self.dist_cache = None  
        self.action_dim_list = args.action_dim_list
        self.action_dim_max = max(self.action_dim_list)
        self.dropout = args.dropout

        self.sp_encoder = EGAT(args)
        self.req_encoder = GAT(args)

        self.value_stream = nn.Sequential(
            NoisyLinear(self.value_in_dim, 100),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            NoisyLinear(100, 50),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            NoisyLinear(50, 1),
        )

        self.advantage_stream = nn.ModuleList()
        for dim in self.action_dim_list:
            self.advantage_stream.append(
                nn.Sequential(
                    NoisyLinear(self.adv_in_dim, 100),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                    NoisyLinear(100, 50),
                    nn.ReLU(),
                    nn.Dropout(self.dropout),
                    NoisyLinear(50, dim),
                )
            )
        self.noise_scale = 1.0  # 初始噪声强度
    def forward(self, state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask=None, preference=None):
        sp_feature_vector = self.sp_encoder(sp_node, sp_edge, sp_adj)
        if isinstance(req_node, tuple):
            req_feature_vector = torch.stack(
                [self.req_encoder(node, adj) for node, adj in zip(req_node, req_adj)], dim=0
            )
        else:
            req_feature_vector = self.req_encoder(req_node, req_adj)

        state = torch.cat([sp_feature_vector, req_feature_vector, state], dim=-1)

        if preference is None:
            if state.dim() == 1:
                preference_expanded = torch.zeros(self.preference_dim, dtype=state.dtype, device=state.device)
            else:
                preference_expanded = torch.zeros(
                    (state.size(0), self.preference_dim), dtype=state.dtype, device=state.device
                )
        else:
            preference = preference.to(device=state.device, dtype=state.dtype)
            if state.dim() == 1:
                preference_expanded = preference.reshape(-1)
            else:
                if preference.dim() == 1:
                    preference = preference.unsqueeze(0)
                preference_expanded = preference.expand(state.size(0), -1)

        state = torch.cat([state, preference_expanded], dim=-1)

        instance_loads = sp_node.max(dim=-2).values

        # 价值流：看到全部实例负载
        value = torch.einsum(
            "...jk->...kj",
            self.value_stream(torch.cat([state, instance_loads], dim=-1))
            .repeat_interleave(self.action_group, dim=-1)
            .unsqueeze(-2),
        )
        e = sp_edge[0] if sp_edge.dim() == 3 else sp_edge
        if self.dist_cache is None or self.dist_cache.device != sp_node.device:
            n = e.size(0)
            D = e.float()
            D = torch.where(D <= 0, torch.full_like(D, 1e9), D).fill_diagonal_(0)
            for k in range(n):
                D = torch.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
            self.dist_cache = D
        D = self.dist_cache
        instance_nodes = sp_node.argmax(dim=-2)  # (...,96) 每实例部署节点
        dist_full = D[instance_nodes]  # (...,96,16)
        idx2 = instance_nodes.unsqueeze(-1).expand(*instance_nodes.shape, instance_nodes.size(-1))
        dist_full = dist_full.gather(-1, idx2)  # (...,96,96)
        grp_idx = torch.arange(
            dist_full.size(-1), device=dist_full.device
        ).div(self.inst_per_group, rounding_mode='floor')
        same_grp = (grp_idx[:, None] == grp_idx[None, :])  # (96,96)
        if dist_full.dim() == 3:
            same_grp = same_grp.unsqueeze(0)  
        dist_full = torch.where(
            same_grp, torch.full_like(dist_full, 1e9), dist_full
        )
        dist_feature = dist_full.min(dim=-1).values  # (...,96)

        grp_loads = instance_loads.reshape(*instance_loads.shape[:-1], self.action_group, self.inst_per_group) \
            .mean(dim=-1)  # (...,8)

        advantage_outs = []
        for g, out_layer in enumerate(self.advantage_stream):
            g_loads = instance_loads[..., g * self.inst_per_group:(g + 1) * self.inst_per_group]
            g_dists = dist_feature[..., g * self.inst_per_group:(g + 1) * self.inst_per_group]
            advantage_outs.append(out_layer(torch.cat([state, g_loads, g_dists, grp_loads], dim=-1)))
        multi_advantage = torch.stack(advantage_outs, dim=-2)
        multi_q_values = value + (multi_advantage - multi_advantage.mean(-1, keepdim=True))

        if mask is not None:
            mask = mask.clone()
            mask[mask == 1.0] = float("-inf")
            multi_q_values += mask

        return multi_q_values

    def reset_noise(self):
        for layer in self.value_stream:
            if isinstance(layer, NoisyLinear):
                layer.reset_noise()
        for group in self.advantage_stream:
            for layer in group:
                if isinstance(layer, NoisyLinear):
                    layer.reset_noise()
    def set_noise_scale(self, scale):
        self.noise_scale = scale
        for layer in self.value_stream:
            if isinstance(layer, NoisyLinear):
                layer.noise_scale = scale
        for group in self.advantage_stream:
            for layer in group:
                if isinstance(layer, NoisyLinear):
                   layer.noise_scale = scale

class AdvancedAgent:

    def __init__(self, args):
        self.state_dim = args.state_dim
        self.action_dim_list = args.action_dim_list
        self.action_group = len(self.action_dim_list)
        self.action_dim_max = max(self.action_dim_list)
        self.lr = args.lr
        self.gamma = args.gamma
        self.n_step = getattr(args, 'n_step', 1)  # n步TD
        self.tau = args.tau
        self.buffer_capacity = args.buffer_capacity
        self.batch_size = args.batch_size
        self.num_request = args.num_request
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.q_net = AdvancedDQN(args).to(self.device)
        self.target_net = AdvancedDQN(args).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = PCGrad(optim.Adam(self.q_net.parameters(), lr=self.lr))
        self.buffer = Memory(args)

        # CDPS偏好库
        self.preference_lib = PreferenceLibrary(
            n_prefs=15,              # 偏好库大小 |P|
            K=3,                     # 锦标赛候选数 K
            initial_score=1.0,       # 乐观初始得分 s_0
            decay=0.998,             # 全局衰减因子 η
            beta_hist=0.4,           # 历史经验权重 ψ，平衡Q值即时预估与历史得分
            epsilon_init=0.5,        # 初始随机保留概率 ε_0
            rho=0.999,               # ε衰减系数 ρ
            device=self.device.type,
        )
        # 全局 episode 计数器
        self.global_episode = 0
        self.boltzmann_tau = 1.0

    def _to_device(self, *items):
        moved = []
        for item in items:
            if torch.is_tensor(item):
                moved.append(item.to(self.device))
            else:
                moved.append(item)
        return moved

    def select_action(self, state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask,
                      preference_lib=None, is_training=True, mask_skip=False, use_best_pref=False,
                      boltzmann=False, eps_greedy=0.0):
        if preference_lib is None:
            preference_lib = self.preference_lib

        state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask = self._to_device(
            state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask
        )

        with torch.no_grad():
            if is_training:
                self.q_net.reset_noise()  # 每个 step 采样新噪声，保证随机探索
                if use_best_pref:
                    winner_w = preference_lib.get_best_preference()
                    winner_idx = None
                    winner_q = None
                else:
                    winner_w, winner_idx, winner_q = preference_lib.tournament_select(
                        self.q_net, state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask
                    )
            else:
                # 测试时使用历史得分最高的偏好，保证评估稳定性
                winner_w = preference_lib.get_best_preference()
                winner_idx = None
                winner_q = None

            winner_w = winner_w.to(dtype=torch.float32)
            if winner_q is not None:
                # 复用锦标赛批量前向中胜者的Q值行（(G,A)，与单样本前向同构），避免重复前向
                q_values = winner_q
            else:
                q_values = self.q_net(state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask, winner_w)
            if is_training and eps_greedy > 0 and random.random() < eps_greedy:
                probs_rand = torch.softmax(q_values, dim=-1)  # masked(-inf) -> 0
                actions = torch.distributions.Categorical(probs_rand).sample()
            elif boltzmann:
                probs = torch.softmax(q_values / self.boltzmann_tau, dim=-1)
                actions = torch.distributions.Categorical(probs).sample()
            else:
                actions = q_values.argmax(dim=-1, keepdim=False)
            if mask_skip:
                skip_flags = actions == 0
                if skip_flags.any():
                    inst_best = q_values[:, 1:].argmax(dim=-1) + 1
                    actions = torch.where(skip_flags, inst_best, actions)

        return actions.detach().cpu(), winner_w.detach().cpu(), winner_idx

    def select_action_with_preference(self, state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask,
                                      preference_lib=None, is_training=True):
        return self.select_action(
            state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask,
            preference_lib=preference_lib, is_training=is_training
        )

    def train(self, verbose=False):
        self.q_net.reset_noise()  # 训练前采样新噪声
        self.target_net.reset_noise()
        loss_list = []
        for i in range(self.num_request):
            transitions, indexes, weights = self.buffer.pattern_memories[i].sample_experience()
            (
                sp_nodes,
                sp_edges,
                sp_adjs,
                req_nodes,
                req_adjs,
                states,
                actions,
                rewards,
                next_sp_nodes,
                next_req_nodes,
                next_req_adjs,
                next_states,
                next_req_masks,
                preferences,
                heuristic_acts,
                req_ids,
            ) = zip(*transitions)

            sp_nodes = torch.stack(sp_nodes, dim=0).to(self.device)
            sp_edges = torch.stack(sp_edges, dim=0).to(self.device)
            sp_adjs = torch.stack(sp_adjs, dim=0).to(self.device)
            req_nodes = torch.stack(req_nodes, dim=0).to(self.device)
            req_adjs = torch.stack(req_adjs, dim=0).to(self.device)
            states = torch.stack(states, dim=0).to(self.device)
            actions = torch.stack(actions, dim=0).unsqueeze(-1).to(self.device)
            rewards = torch.stack(rewards, dim=0).to(self.device)
            next_sp_nodes = torch.stack(next_sp_nodes, dim=0).to(self.device)
            next_req_nodes = tuple(node.to(self.device) for node in next_req_nodes)
            next_req_adjs = tuple(adj.to(self.device) for adj in next_req_adjs)
            next_states = torch.stack(next_states, dim=0).to(self.device)
            next_req_masks = torch.stack(next_req_masks, dim=0).to(self.device)
            preferences = torch.stack(preferences, dim=0).to(device=self.device, dtype=states.dtype)
            heuristic_acts = torch.stack(heuristic_acts, dim=0).to(device=self.device)  # (B, G)

    
            self.q_net.eval()
            self.target_net.eval()

            q_logits = self.q_net(
                states, sp_nodes, sp_adjs, sp_edges, req_nodes, req_adjs, preference=preferences
            )  # (B, G, A) 均值前向，同时用于TD与行为克隆辅助损失
            current_q_values = q_logits.gather(-1, actions)  

            next_actions = self.q_net(
                next_states, next_sp_nodes, sp_adjs, sp_edges, next_req_nodes,
                next_req_adjs, next_req_masks, preferences
            ).argmax(-1, keepdim=True) 

            next_q_values = self.target_net(
                next_states, next_sp_nodes, sp_adjs, sp_edges, next_req_nodes,
                next_req_adjs, preference=preferences
            ).gather(-1, next_actions)  

            self.q_net.train()
            self.target_net.train()

            rewards_exp = rewards.unsqueeze(-1) / self.action_group  # (B,1,1)，奖励以形状(B,1)存储
            gamma_n = self.gamma ** self.n_step  # n步TD折扣（n=1时即标准单步DDQN）
            td_all = (rewards_exp + gamma_n * next_q_values - current_q_values).squeeze(-1)  # (B,G)
            td_errors = td_all.mean(dim=-1)  # (B,) 用于PER优先级
            self.buffer.update(indexes, td_errors.detach().cpu().numpy(), req_ids[0])
            losses = (torch.tensor(weights, dtype=td_errors.dtype, device=self.device)
                      * (td_all ** 2).mean(dim=-1))
            loss_list.append(losses.mean())

        self.optimizer.zero_grad()
        self.optimizer.pc_backward(loss_list)
        self.optimizer.step()

        for target_param, policy_param in zip(self.target_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1 - self.tau) * target_param.data)

        self.q_net.reset_noise()
        train_average_loss = torch.stack(loss_list).mean().item()
        if verbose:
            print('train_average_loss', train_average_loss)
        return train_average_loss

    def test_setting(self):
        self.q_net.eval()
        self.target_net.eval()
        self.q_net.reset_noise()
        self.target_net.reset_noise()
        self.q_net.set_noise_scale(0.0)
        self.target_net.set_noise_scale(0.0)

    def save(self, break_point):
        # 1. 定义一个绝对路径的保存目录
        save_dir = os.path.join(BASE_DIR, 'save')
    
    # 2. 如果这个目录不存在，就自动创建它
        os.makedirs(save_dir, exist_ok=True)

    # 3. 拼接出完整的文件路径
        full_save_path = os.path.join(save_dir, 'DQN_trained_model_{}.pt'.format(break_point))
    
        torch.save({
            'version': 'pamris_v1',
            'q_net': self.q_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.optimizer.state_dict(),
            'preference_lib': self.preference_lib.state_dict(),
            'global_episode': self.global_episode
        }, full_save_path)

        
        self.buffer.save(break_point)

    def load(self, break_point, load_buffer=True):
        save_dir = os.path.join(BASE_DIR, 'save')
        file_path = os.path.join(save_dir, 'DQN_trained_model_{}.pt'.format(break_point))
        checkpoint = torch.load(file_path, map_location=self.device, weights_only=False)
        if checkpoint.get('version') not in ('cdps_hces_v1', 'pamris_v1'):
            raise RuntimeError(f'Checkpoint {break_point} is from old code (no cdps_hces_v1/pamris_v1 marker)')
        #checkpoint = torch.load(file_path, map_location='cpu')
        # 恢复偏好库状态
        if 'preference_lib' in checkpoint:
            self.preference_lib.load_state_dict(checkpoint['preference_lib'])
        # 恢复全局 episode 计数器（支持跨 train_agent 续训噪声连续衰减）
        if 'global_episode' in checkpoint:
            self.global_episode = checkpoint['global_episode']
        elif 'noise_sigma_current' in checkpoint:
            # 兼容旧版 checkpoint（无 global_episode），根据旧 noise 值反推 episode
            old_sigma = checkpoint['noise_sigma_current']
            import math
            self.global_episode = int(math.log(old_sigma / self.noise_sigma_init) / math.log(self.noise_gamma))
        #checkpoint = torch.load('./save/DQN_trained_model_{}.pt'.format(break_point), map_location='cpu')
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.optimizer.load_state_dict(checkpoint['optimizer'])
        for state in self.optimizer.optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(self.device)
        if load_buffer:
            self.buffer.load(break_point)

    def q_num(self):
        print('total parameters of q_net:{}'.format(sum(p.numel() for p in self.q_net.parameters())))
