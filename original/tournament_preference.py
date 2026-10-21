# 竞争驱动偏好选择模块 CDPS
# Competition-Driven Preference Selection
import torch
import numpy as np
import math


class PreferenceLibrary:
    """
    偏好库 + 竞争驱动偏好选择

    核心流程:
      步骤一: 从偏好库中均匀随机抽取 K 组候选偏好
      步骤二: 利用在线Q网络预测每组候选偏好的最大动作价值
      步骤三: 对Q值和历史得分分别进行Min-Max归一化
      步骤四: 计算竞争得分 
      步骤五: ε-随机保留 vs argmax确定赢家）

    偏好库演化:
      - 赢家得分更新
      - 全局衰减
    """

    def __init__(self, n_prefs=20, K=5, initial_score=1.0, decay=0.998,
                 beta_hist=0.4, epsilon_init=0.5, rho=0.999, device='cpu'):
        """
        :param n_prefs: 偏好库大小
        :param K: 锦标赛候选数 K
        :param initial_score: 乐观初始历史得分 s_0，避免未充分探索的偏好被过早淘汰
        :param decay: 全局衰减因子 η
        :param beta_hist: 历史经验权重系数 ψ ∈ [0,1]）
                          ψ=0: 完全依赖Q网络即时预估
                          ψ=1: 完全依赖历史得分
        :param epsilon_init: 初始随机保留概率 ε_0）
        :param rho: 随机保留概率衰减系数 ρ）
        :param device: 计算设备
        """
        self.K = K
        self.decay = decay
        self.beta_hist = beta_hist
        self.epsilon_init = epsilon_init
        self.rho = rho
        self.device = device
        self.step_count = 0  # 全局时间步计数器（用于ε指数衰减）

        # ===== 偏好库初始化 =====
        # 初始偏好从SLA满足导向开始（α=0时集中分布），覆盖到完全负载均衡导向
        weights = []
        for i in range(n_prefs):
            w_delay = 1.0 - i / (n_prefs - 1) if n_prefs > 1 else 0.8
            w_load = 1.0 - w_delay
            weights.append([w_delay, w_load])

        # 库中每一项: [历史累计得分, SLA权重, 负载均衡权重]
        # 乐观初始化：所有偏好初始得分相同
        self.library = [[initial_score, w[0], w[1]] for w in weights]
        self._update_tensors()

    def _update_tensors(self):
        """同步Python列表到PyTorch张量"""
        self.scores = torch.tensor([x[0] for x in self.library], device=self.device)
        self.weights = torch.tensor([[x[1], x[2]] for x in self.library], device=self.device)

    def _compute_epsilon(self):
        """
        计算当前时间步的随机保留概率
        指数衰减：训练初期ε大（高随机性），逐渐减小（依赖Q值）
        """
        return self.epsilon_init * (self.rho ** self.step_count)

    def tournament_select(self, q_net, state, sp_node, sp_adj, sp_edge, req_node, req_adj, mask):
        """
        竞争驱动偏好选择 CDPS

        步骤一: 随机抽取 K 组候选偏好
        步骤二: Q网络预估每组候选的最大动作价值
        步骤三: Min-Max归一化Q值和历史得分
        步骤四: 竞争得分 
        步骤五: ε-随机 vs argmax

        返回: winner_w 
        """
        self.step_count += 1

        if len(self.library) < self.K:
            # 候选不足时返回默认偏好
            default = torch.tensor([0.8, 0.2], device=self.device)
            return default, -1, None

        # ===== 步骤一：候选抽取=====
        indices = np.random.choice(len(self.library), self.K, replace=False)
        cand_weights = self.weights[indices]  # (K, 2)

        # ===== 步骤二：候选评估=====
        K = self.K

        def expand_batch(x):
            if x.dim() == 1:
                return x.unsqueeze(0).expand(K, -1)
            return x.unsqueeze(0).expand(K, *x.shape)

        q_vals = q_net(
            expand_batch(state),
            expand_batch(sp_node),
            expand_batch(sp_adj),
            expand_batch(sp_edge),
            expand_batch(req_node),
            expand_batch(req_adj),
            expand_batch(mask),
            cand_weights,
        )  # (K, action_group, action_dim)

        # 每个动作组选择最大Q值并求和
        selected = q_vals.argmax(dim=-1)  # (K, action_group)
        group_idx = torch.arange(q_vals.size(1), device=q_vals.device).unsqueeze(0)  # (1, action_group)
        q_max_tensor = q_vals[
            torch.arange(K, device=q_vals.device).unsqueeze(1),
            group_idx.expand(K, -1),
            selected,
        ].sum(dim=-1)  # (K,)

        hist_scores = self.scores[indices].clone()

        # ===== 步骤三：Min-Max归一化处理 =====
        q_min, q_max_val = q_max_tensor.min(), q_max_tensor.max()
        if q_max_val > q_min:
            q_norm = (q_max_tensor - q_min) / (q_max_val - q_min)
        else:
            q_norm = torch.zeros_like(q_max_tensor)

        h_min, h_max = hist_scores.min(), hist_scores.max()
        if h_max > h_min:
            h_norm = (hist_scores - h_min) / (h_max - h_min)
        else:
            h_norm = torch.zeros_like(hist_scores)

        # ===== 步骤四：竞争得分计算=====
        # score = (1-β)*norm_Q + β*norm_hist
        competition_scores = (1 - self.beta_hist) * q_norm + self.beta_hist * h_norm

        # ===== 步骤五：赢家确定=====
        # 以概率ε随机保留一个候选，否则选竞争得分最高的
        epsilon = self._compute_epsilon()
        if np.random.random() < epsilon:
            # 随机保留
            winner_local_idx = np.random.randint(0, self.K)
        else:
            # 竞争得分最高者获胜
            winner_local_idx = competition_scores.argmax().item()

        winner_idx = indices[winner_local_idx]
        winner_w = self.weights[winner_idx].clone()

        # 顺带返回胜者偏好对应的Q值行（已在前向中算出），供动作选择复用，省一次前向
        return winner_w, winner_idx, q_vals[winner_local_idx]

    def update_score(self, idx, reward):
        """
        更新赢家偏好的历史得分
        s_i = s_i + R
        """
        if 0 <= idx < len(self.library):
            self.library[idx][0] += reward
            self._update_tensors()

    def apply_decay(self):
        """
        全局衰减
        s_i = ρ * s_i,  ρ ∈ (0,1)
        逐步降低历史经验的权重，使竞争结果更多反映近期环境反馈
        """
        for item in self.library:
            item[0] *= self.decay
        self._update_tensors()

    def get_best_preference(self):
        """
        推理时使用：直接取历史得分最高的偏好
        """
        best = max(self.library, key=lambda x: x[0])
        return torch.tensor([best[1], best[2]], device=self.device)

    def state_dict(self):
        """返回偏好库的状态，用于保存/恢复"""
        return {
            'library': self.library,
            'K': self.K,
            'decay': self.decay,
            'beta_hist': self.beta_hist,
            'epsilon_init': self.epsilon_init,
            'rho': self.rho,
            'step_count': self.step_count,
        }

    def load_state_dict(self, state_dict):
        """从保存的状态恢复偏好库）"""
        self.library = state_dict['library']
        self.K = state_dict['K']
        self.decay = state_dict['decay']
        self.beta_hist = state_dict.get('beta_hist', 0.4)
        self.epsilon_init = state_dict.get('epsilon_init', 0.5)
        if 'rho' in state_dict:
            self.rho = state_dict['rho']
        elif 'epsilon_decay' in state_dict:
            self.rho = math.exp(-state_dict['epsilon_decay'])
        else:
            self.rho = 0.999
        self.step_count = state_dict.get('step_count', 0)
        self._update_tensors()
