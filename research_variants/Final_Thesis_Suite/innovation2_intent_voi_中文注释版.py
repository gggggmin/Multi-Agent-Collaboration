"""
第四章（创新二）核心调度器代码（中文 + PyTorch 5大知识点逐行标注版）：
IntentVOIBandit —— 意图保持残差神经 VOI 上下文老虎机

你可以直接按下面的标签在代码里找到全部 5 个 PyTorch 知识点：
  【PyTorch 知识点 1：张量 Tensor】        -> __init__ 中创建 self.x_tensor
  【PyTorch 知识点 2：搭网络积木】         -> __init__ 中 nn.Sequential(nn.Linear, nn.Tanh...)
  【PyTorch 知识点 3：损失函数 Loss】      -> observe_pair 中 binary_cross_entropy_with_logits
  【PyTorch 知识点 4：训练 4 件套】        -> observe_pair 中 zero_grad / backward / step
  【PyTorch 知识点 5：推理模式 no_grad】   -> _feature_matrix 中 with torch.no_grad()
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn


# 提取 8 维测试代码断言结构特征（修之前就能看到的特征）
def extract_intent_features(task: Dict) -> List[float]:
    code = str(task.get("source", ""))
    tb = str(task.get("diagnosis", {}).get("traceback", ""))
    return [
        min(code.count("assert "), 3) / 3.0,  # 断言数量密度
        float("is_visible(" in code),         # 是否只查可见性
        float("input_value(" in code),
        float("exact=True" in code),          # 是否精确匹配
        float("wait_for(" in code),
        float("==" in code),                  # 是否等号精确比较
        float("get_by_role(" in code),
        float("strict mode" in tb),           # 报错是否是多元素严格模式冲突
    ]


class IntentVOIBandit:
    """意图保持残差神经 VOI 上下文老虎机（核心调度大脑）"""

    def __init__(
        self,
        tasks: List[Dict],
        vectors: List[np.ndarray],
        seed: int = 0,
        *,
        budget: Optional[int] = None,
        variant: str = "full",
        prior_strength: float = 2.0,
        voi_gamma: float = 0.75,
        residual_warmup: float = 8.0,
    ):
        self.variant = variant
        self.limit = float(max(1, len(tasks) if budget is None else budget))
        self.spent = 0.0
        self.prior_strength = float(prior_strength)
        self.voi_gamma = 0.0 if variant == "no_voi" else float(voi_gamma)
        self.residual_warmup = float(residual_warmup)

        # 记录每个故障所属的“故障类别”和“页面模板（family）”——用于后面的模板共享
        self.cats = np.asarray([str(t["diagnosis"]["category"]) for t in tasks])
        self.fams = np.asarray(
            [str(t.get("family", t.get("scenario", "__none__"))) for t in tasks]
        )
        self.has_family = variant != "no_family" and len(set(self.fams.tolist())) > 1
        self.cost = np.asarray([float(t.get("cost", 1.0)) for t in tasks], dtype=float)

        # 拼接 16 维基础特征 + 8 维断言意图特征 = 24 维输入特征
        base_mat = np.asarray(vectors, dtype=np.float64)
        intent_mat = np.asarray([extract_intent_features(t) for t in tasks], dtype=np.float64)
        self.base_x = base_mat
        self.full_x = np.column_stack([base_mat, intent_mat])

        # =====================================================================
        # 【PyTorch 知识点 1：张量 Tensor】
        # 把 (故障总数, 24) 的二维表格转成 PyTorch 浮点张量，方便喂给神经网络
        # =====================================================================
        self.x_tensor = torch.tensor(self.full_x, dtype=torch.float32)

        # =====================================================================
        # 【PyTorch 知识点 2：搭网络积木（nn.Sequential + nn.Linear + nn.Tanh）】
        # 搭一个极轻的小残差网络：24 维输入 -> 12 个神经元 -> 6 维残差特征 -> 2 个输出头
        # =====================================================================
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 6000)
            self.encoder = nn.Sequential(
                nn.Linear(self.full_x.shape[1], 12),  # 第 1 层全连接：24 -> 12
                nn.Tanh(),                            # 激活函数：把数值压到 (-1, 1) 并引入非线性
                nn.Linear(12, 6),                     # 第 2 层全连接：12 -> 6（输出 6 维残差特征）
                nn.Tanh(),
            )
            # 输出头：同时预测 2 个值 -> [头0: 能不能跑绿, 头1: 跑绿后是不是真有效(非伪修复)]
            self.head = nn.Linear(6, 2)

            # 刻意把初始权重缩得很小（gain=0.25），保证刚开始残差接近 0，不瞎干扰线性保底
            for m in self.encoder.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.25)
                    nn.init.zeros_(m.bias)
            nn.init.xavier_uniform_(self.head.weight, gain=0.25)
            nn.init.zeros_(self.head.bias)

        # 绑定优化器 Adam（带 weight_decay=0.01 防过拟合）
        self.opt = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.head.parameters()),
            lr=0.015,
            weight_decay=1e-2,
        )
        self.idx: List[int] = []            # 已经修过的故障下标
        self.feedback: List[List[float]] = []  # 每个修过故障的反馈 [是否变绿, 是否真有效]

    # =========================================================================
    # 【算法机关 1：门控残差特征】保底线性特征 + 水龙头门控 × 神经残差
    # =========================================================================
    def _feature_matrix(self) -> np.ndarray:
        n = len(self.idx)
        ones = np.ones((len(self.base_x), 1), dtype=np.float64)
        # 样本太少（<4）时直接关掉神经网络，100% 靠线性特征保底
        if self.variant == "no_residual" or n < 4:
            return np.column_stack([self.base_x, ones])

        gate = n / (n + self.residual_warmup)  # 门控水龙头：样本越多，阀门越开
        # =====================================================================
        # 【PyTorch 知识点 5：推理模式 torch.no_grad()】
        # 这里只是提取特征来打分，不改权重，所以关掉自动求导
        # =====================================================================
        with torch.no_grad():
            res = self.encoder(self.x_tensor).numpy().astype(np.float64)
        return np.column_stack([self.base_x, ones, gate * res])

    # =========================================================================
    # 【算法机关 2：模板共享权重（经验贝叶斯 F 比）】
    # 在线算“不同模板之间的差异 ÷ 模板内部的差异”：
    #   差异越大 -> 说明模板共享越有用 -> 自动给高权重；
    #   没差异（负对照）-> 自动缩回低权重，绝不瞎共享。
    # =========================================================================
    @staticmethod
    def _group_signal_weight(groups: np.ndarray, ix: np.ndarray, y: np.ndarray) -> float:
        if len(y) < 3:
            return 1.0
        obs_g = groups[ix]
        uniq = np.unique(obs_g)
        if len(uniq) < 2:
            return 1.0
        global_mean = float(y.mean())
        between = sum(len(y[obs_g == g]) * (float(y[obs_g == g].mean()) - global_mean) ** 2 for g in uniq)
        within = sum(float(((y[obs_g == g] - float(y[obs_g == g].mean())) ** 2).sum()) for g in uniq)
        f_ratio = (between / max(len(uniq) - 1, 1)) / (within / max(len(y) - len(uniq), 1) + 0.05)
        return float(np.clip(0.2 + 0.7 * f_ratio, 0.2, 1.6))

    # =========================================================================
    # 【算法机关 3：单头贝叶斯岭回归 + 模板/类别双层收缩】
    # axis=0 算“执行变绿概率”；axis=1 只用变绿样本算“意图保持(非伪修复)概率”
    # =========================================================================
    def _score_head(self, z: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_tasks = len(z)
        if not self.idx:
            return np.full(n_tasks, 0.5), np.full(n_tasks, self.prior_strength), np.ones(n_tasks)
        labels = np.asarray(self.feedback, dtype=np.float64)[:, axis]
        known = labels >= 0  # axis=1 时，没变绿的样本记为 -1，这里自动过滤掉不参与计算
        if not np.any(known):
            return np.full(n_tasks, 0.5), np.full(n_tasks, self.prior_strength), np.ones(n_tasks)

        y = labels[known]
        ix = np.asarray(self.idx, dtype=int)[known]
        x_obs = z[ix]
        inv = np.linalg.inv(1.5 * np.eye(z.shape[1]) + x_obs.T @ x_obs)
        global_prior = float(np.clip((1.0 + y.sum()) / (2.0 + len(y)), 0.1, 0.9))
        mu = np.clip(global_prior + z @ (inv @ (x_obs.T @ (y - global_prior))), 0.02, 0.98)
        var = np.maximum(0.0, ((z @ inv) * z).sum(axis=1))

        # 把同类别、同页面模板的历史成败记录按自适应权重融合进来（模板共享！）
        w_cat = self._group_signal_weight(self.cats, ix, y)
        cat_match = (self.cats[:, None] == self.cats[ix][None, :]).astype(np.float64)
        w_fam = self._group_signal_weight(self.fams, ix, y) if self.has_family else 0.0
        fam_match = (self.fams[:, None] == self.fams[ix][None, :]).astype(np.float64) if self.has_family else np.zeros_like(cat_match)

        k0 = self.prior_strength
        eff_n = k0 + w_fam * fam_match.sum(axis=1) + w_cat * cat_match.sum(axis=1)
        mean = (k0 * mu + w_fam * (fam_match @ y) + w_cat * (cat_match @ y)) / eff_n
        return np.clip(mean, 0.01, 0.99), eff_n, var

    # =========================================================================
    # 【算法机关 4：预算摊销信息价值（VOI）选下一个要修的故障】
    # 核心：算“花 1 次预算探这个模板的底，剩下预算还能在同模板兄弟上多赚几个？”
    # =========================================================================
    def choose(self, pending: List[int]) -> int:
        if not self.idx:
            return min(pending, key=lambda j: self.cost[j])
        z = self._feature_matrix()
        g_mean, g_n, _ = self._score_head(z, 0)  # 头 0：变绿概率
        h_mean, h_n, _ = self._score_head(z, 1)  # 头 1：变绿后真有效(非伪修复)概率
        p_mean = g_mean * h_mean                 # 真实有效概率 = 变绿 × 意图保持
        p_n = np.minimum(g_n, h_n)
        rates = p_mean / self.cost               # 单位成本的眼前期望收益

        pool = np.asarray(pending, dtype=int)
        active_g = self.fams if self.has_family else self.cats
        pool_g = active_g[pool]
        scores = rates.copy()
        rem_budget = max(0.0, self.limit - self.spent)

        for label in np.unique(pool_g):
            ix = pool[pool_g == label]
            others = pool[pool_g != label]
            if len(ix) < 2 or len(others) == 0:
                continue
            alt = float(rates[others].max())     # 别的模板里目前最好的收益
            p, n_eff, cost = p_mean[ix], p_n[ix], self.cost[ix]
            # 模拟一步贝叶斯更新：如果这次成功，后验涨到 r_up；如果失败，跌到 r_dn
            r_up = ((p * n_eff + 1.0) / (n_eff + 1.0)) / cost
            r_dn = ((p * n_eff) / (n_eff + 1.0)) / cost
            # 算单步信息价值 VOI（如果 alt 已经接近 1.0，VOI 自动归零，绝不浪费预算！）
            voi = np.maximum(0.0, p * np.maximum(r_up, alt) + (1.0 - p) * np.maximum(r_dn, alt) - np.maximum(rates[ix], alt))
            # 乘以剩余预算下还能受益的同模板兄弟数量
            affordable = np.clip(np.floor((rem_budget - cost) / cost), 0.0, float(len(ix) - 1))
            scores[ix] += self.voi_gamma * affordable * voi

        return max(pending, key=lambda i: float(scores[i]))

    # =========================================================================
    # 每修完 1 个故障，收到浏览器+意图门禁的真实反馈后，在线微调小残差网络
    # =========================================================================
    def observe_pair(self, i: int, passed: bool, valid: bool) -> None:
        self.idx.append(i)
        self.spent += float(self.cost[i])
        # 如果没变绿，意图头记 -1（不更新意图头）
        self.feedback.append([float(passed), float(valid) if passed else -1.0])
        if self.variant == "no_residual" or len(self.idx) < 4:
            return

        # 【PyTorch 知识点 1：张量】把反馈记录转成张量
        y = torch.tensor(self.feedback, dtype=torch.float32)
        known = y >= 0
        for _ in range(3):  # 每来一条新反馈，快速微调 3 步
            emb = self.encoder(self.x_tensor[self.idx])   # 过残差编码器
            logits = self.head(emb)                       # 过双头输出层
            # 【PyTorch 知识点 3：损失函数 Loss】二元交叉熵（判断 成功/失败）
            loss = nn.functional.binary_cross_entropy_with_logits(logits[known], y[known])
            # 【PyTorch 知识点 4：训练 4 件套】清梯度 -> 算梯度 -> 改权重
            self.opt.zero_grad()  # ① 清空旧梯度
            loss.backward()       # ② 自动求导
            self.opt.step()       # ③ 更新 encoder 和 head 的权重
