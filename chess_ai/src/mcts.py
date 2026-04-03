"""
mcts.py — Monte Carlo Tree Search (MCTS)

实现 AlphaZero 风格的 PUCT（Predictor + Upper Confidence Trees）搜索。

核心思想：
  用神经网络提供走法先验概率 P(s,a) 和局面估值 v(s)，
  然后通过 PUCT 公式平衡探索和利用，迭代搜索最优走法。

PUCT 选择公式:
  U(s, a) = Q(s, a) + c_puct · P(s, a) · sqrt(N(s)) / (1 + N(s, a))

  其中:
    Q(s, a)   = W(s, a) / N(s, a)  平均动作价值（N>0时）
    P(s, a)   = 神经网络策略先验
    N(s)      = 父节点访问总次数
    N(s, a)   = 该动作的访问次数
    c_puct    = 探索常数（超参数，通常 1.0~4.0）

搜索流程（每次模拟）:
  1. Selection:   从根节点沿 argmax PUCT 路径向下，直到叶节点
  2. Expansion:   用神经网络评估叶节点，展开其子节点
  3. Backpropagation: 沿路径更新 N 和 W（注意视角翻转！）

重要细节:
  - 根节点需要加 Dirichlet 噪声 η ~ Dir(α) 以保证探索性
  - 视角翻转：每次换边时，price 从对方视角看是负的
  - 游戏结束节点：直接用规则判断结果，不调用网络
"""

import math
import numpy as np
import chess
from typing import Optional, Dict, List, Tuple

from board import board_to_planes, get_legal_move_mask, _move_to_index, _index_to_move, NUM_MOVES


# ─────────────────────────────────────────────
# MCTS 树节点
# ─────────────────────────────────────────────

class MCTSNode:
    """
    MCTS 搜索树中的一个节点，对应一个棋盘状态。

    Attributes:
        parent:       父节点（根节点为 None）
        move:         从父节点到达本节点的走法（根节点为 None）
        prior:        从父节点的策略网络获得的先验概率 P(parent, move)
        children:     子节点字典 {chess.Move: MCTSNode}
        N:            该节点的访问计数
        W:            该节点的总价值（从当前节点的走法角度看）
        is_expanded:  是否已展开（即已调用过神经网络）

    注意：Q(s,a) = W / N，不作为属性存储，用 property 计算。
    """

    def __init__(
        self,
        parent: Optional["MCTSNode"] = None,
        move: Optional[chess.Move] = None,
        prior: float = 0.0,
    ):
        self.parent = parent
        self.move = move
        self.prior = prior

        self.children: Dict[chess.Move, "MCTSNode"] = {}
        self.N: int = 0
        self.W: float = 0.0
        self.is_expanded: bool = False

    @property
    def Q(self) -> float:
        """平均动作价值 Q = W / N（未访问时为 0）。"""
        return self.W / self.N if self.N > 0 else 0.0

    def is_leaf(self) -> bool:
        """是否为叶节点（未展开或无子节点）。"""
        return not self.is_expanded or len(self.children) == 0

    def expand(self, policy: np.ndarray, board: chess.Board) -> None:
        """
        展开当前节点：用策略先验为每个合法走法创建子节点。

        参数:
            policy: shape (NUM_MOVES,)，神经网络输出的 softmax 后概率
            board:  对应当前节点的棋盘状态

        注意：
          - 只为合法走法创建子节点
          - 先验概率需要重新归一化（因为 policy 覆盖了所有 NUM_MOVES 个走法，
            但只有合法走法的部分是有效的）
        """
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            self.is_expanded = True
            return

        # 收集合法走法的先验概率
        priors = {}
        for move in legal_moves:
            try:
                idx = _move_to_index(move, board)
                priors[move] = policy[idx] if 0 <= idx < NUM_MOVES else 0.0
            except (ValueError, IndexError):
                priors[move] = 0.0

        # 归一化先验（避免除零）
        total = sum(priors.values())
        if total > 0:
            priors = {m: p / total for m, p in priors.items()}
        else:
            # fallback：均匀分布
            priors = {m: 1.0 / len(legal_moves) for m in legal_moves}

        # 创建子节点
        for move, prior in priors.items():
            self.children[move] = MCTSNode(parent=self, move=move, prior=prior)

        self.is_expanded = True

    def add_dirichlet_noise(self, alpha: float = 0.3, epsilon: float = 0.25) -> None:
        """
        为根节点添加 Dirichlet 噪声，增加根节点的探索性。

        公式：new_prior = (1 - ε) · prior + ε · η
        其中 η ~ Dirichlet(alpha) 是噪声向量。

        应在每次搜索开始时调用一次（仅对根节点）。

        参数:
            alpha:   Dirichlet 分布参数（AlphaZero 对象棋用 0.3）
            epsilon: 噪声混合比例
        """
        if not self.children:
            return
        n = len(self.children)
        noise = np.random.dirichlet([alpha] * n)
        for (move, child), eta in zip(self.children.items(), noise):
            child.prior = (1 - epsilon) * child.prior + epsilon * eta

    def select_child(self, c_puct: float) -> "MCTSNode":
        """
        使用 PUCT 公式选择最佳子节点。

        ── TODO D: 实现 PUCT 选择 ────────────────────────────────────────
        PUCT 公式：
            U(s, a) = Q(s, a) + c_puct · P(s, a) · sqrt(N(s)) / (1 + N(s, a))

        其中：
            Q(s, a)   = child.Q           （平均价值）
            P(s, a)   = child.prior       （先验概率）
            N(s)      = self.N            （父节点访问次数）
            N(s, a)   = child.N           （子节点访问次数）
            c_puct    = 探索系数（参数传入）

        返回 U(s,a) 最大的子节点。

        提示：
            best_score = -float('inf')
            best_child = None
            for child in self.children.values():
                score = ...  # 计算 PUCT 分数
                if score > best_score:
                    ...
            return best_child
        ──────────────────────────────────────────────────────────────────
        """
        # YOUR CODE HERE
        raise NotImplementedError("TODO D: 请实现 select_child 中的 PUCT 公式")

    def backpropagate(self, value: float) -> None:
        """
        从当前节点向根节点反向传播价值。

        ── TODO E: 实现反向传播 ──────────────────────────────────────────
        算法：
            node = self
            while node is not None:
                node.N += 1
                node.W += value
                value = -value     # ← 关键！换行（棋手视角翻转）
                node = node.parent

        为什么要翻转？
            棋局交替走，对当前节点是+的局面，对父节点（对方）就是-的局面。
        ──────────────────────────────────────────────────────────────────
        """
        # YOUR CODE HERE
        raise NotImplementedError("TODO E: 请实现 backpropagate")


# ─────────────────────────────────────────────
# MCTS 搜索器
# ─────────────────────────────────────────────

class MCTS:
    """
    MCTS 搜索器：给定当前棋盘状态，返回走法概率分布。

    使用方法:
        mcts = MCTS(net, config)
        pi = mcts.get_policy(board)           # 返回 (NUM_MOVES,) 概率向量
        move = mcts.select_move(board, temp)  # 根据温度采样走法
    """

    def __init__(self, net, config: dict):
        """
        参数:
            net:    ChessNet 模型（已移至 device）
            config: rl_config.yaml 中的 mcts 部分
        """
        self.net = net
        self.num_simulations = config.get("num_simulations", 200)
        self.c_puct = config.get("c_puct", 2.0)
        self.dirichlet_alpha = config.get("dirichlet_alpha", 0.3)
        self.dirichlet_epsilon = config.get("dirichlet_epsilon", 0.25)

    def _evaluate(self, board: chess.Board) -> Tuple[np.ndarray, float]:
        """
        调用神经网络评估一个局面。

        参数:
            board: 当前棋盘

        返回:
            policy: (NUM_MOVES,) softmax 后的概率
            value:  float ∈ (-1, 1)，从当前方视角
        """
        planes = board_to_planes(board)
        policy, value = self.net.predict(planes)
        return policy, value

    def _simulate(self, root: MCTSNode, board: chess.Board) -> None:
        """
        执行一次 MCTS 模拟（Selection → Expansion → Backpropagation）。

        ── TODO F: 实现单次 MCTS 模拟 ───────────────────────────────────
        请完整实现 AlphaZero 论文中 MCTS 的一次模拟过程（Simulate），
        分为三个核心阶段：Selection, Expansion, Backpropagation。
        
        要求与引导：
          1. 树的遍历与节点选择 (Selection)
             - 如何沿着 PUCT 值最大的路径找到叶节点？
             - 在棋盘上如何同步模拟状态（push 走法）？
          2. 终止状态判断
             - 如果到达棋局终点（is_game_over），应该如何直接根据规则确定胜负价值（value），而不调用神经网络？
          3. 节点展开与评估 (Expansion)
             - 对于未展开的叶节点，如何使用神经网络对其进行局面评估？
             - 如何将模型的 policy 概率挂载到新创建的子节点上？
          4. 价值回传 (Backpropagation)
             - 沿树返回，利用收集到的价值更新各级父节点的 N 和 W。
          5. 状态还原
             - 模拟结束后，请确保棋盘状态（board）恢复原样（pop）。
        ──────────────────────────────────────────────────────────────────
        """
        # YOUR CODE HERE
        raise NotImplementedError("TODO F: 请实现 _simulate")

    def get_policy(self, board: chess.Board, add_noise: bool = True) -> np.ndarray:
        """
        运行 num_simulations 次模拟，返回走法访问次数归一化后的概率。

        这就是 AlphaZero 中的 π(a|s)：访问最多的走法概率最高。

        参数:
            board:     当前棋盘状态（不会被修改）
            add_noise: 是否对根节点添加 Dirichlet 噪声（训练时为 True）

        返回:
            pi: (NUM_MOVES,) 归一化后的走法概率
        """
        root = MCTSNode()
        # 先评估并展开根节点
        policy, _ = self._evaluate(board)
        root.expand(policy, board)
        if add_noise:
            root.add_dirichlet_noise(self.dirichlet_alpha, self.dirichlet_epsilon)

        # 运行 N 次模拟
        for _ in range(self.num_simulations):
            self._simulate(root, board.copy())  # 用 copy 避免副作用

        # 构建访问次数向量
        visits = np.zeros(NUM_MOVES, dtype=np.float32)
        for move, child in root.children.items():
            try:
                idx = _move_to_index(move, board)
                visits[idx] = child.N
            except (ValueError, IndexError):
                pass

        # 归一化（处理全零边界情况）
        total = visits.sum()
        if total > 0:
            return visits / total
        else:
            mask = get_legal_move_mask(board).astype(np.float32)
            return mask / mask.sum() if mask.sum() > 0 else mask

    def get_visit_stats(self, board: chess.Board) -> dict:
        """
        ── TODO MCTS-2: 搜索树访问统计与分析 ──────────────────────────────
        实现此方法，在运行多次模拟（通过 get_policy 可以触发隐式树构建）后提取根节点
        各子节点的统计信息。
        这不仅对调试至关重要，也是我们在真实对弈界面上展示"模型思考过程"的核心源泉。
        
        引导：
          - 返回信息里应当包含哪些细节？（比如各合法走法的访问次数 N，平均价值 Q，先验概率 P）
          - 如何找出最优（访问最多）那一步？
        ──────────────────────────────────────────────────────────────────
        """
        # YOUR CODE HERE
        raise NotImplementedError("TODO MCTS-2: 请实现搜索统计信息提取")

    def select_move(self, board: chess.Board, temperature: float = 1.0) -> chess.Move:
        """
        根据 MCTS 策略和温度采样一个走法。

        temperature=1.0: 按访问次数比例采样（训练初期，保持探索）
        temperature→0:   几乎贪心地选择访问次数最多的走法（评估/推断时）

        参数:
            board:       当前棋盘
            temperature: 采样温度

        返回:
            选择的走法 chess.Move
        """
        pi = self.get_policy(board, add_noise=(temperature > 0))

        legal_indices = [
            _move_to_index(m, board)
            for m in board.legal_moves
            if 0 <= _move_to_index(m, board) < NUM_MOVES
        ]
        if not legal_indices:
            # fallback
            return list(board.legal_moves)[0]

        legal_pi = np.zeros(NUM_MOVES)
        for idx in legal_indices:
            legal_pi[idx] = pi[idx]

        if temperature == 0 or temperature < 1e-6:
            chosen_idx = np.argmax(legal_pi)
        else:
            # ── TODO MCTS-1: 实现温度采样机制 ─────────────────────────────
            # 在 AlphaZero 中，探索程度由温度参数 T（temperature）控制。
            # 请利用得到的动作先验概率 legal_pi，对其进行温度放缩后，采样出一个具体的动作。
            # 
            # 引导：
            #   - 放缩公式一般为 pi^(1/T)。
            #   - 放缩后的概率分布可能会不再加和为1，你需要做一遍归一化（注意加非常小的 epsilon 防除零）。
            #   - 使用 np.random.choice 进行随机构建。
            # ──────────────────────────────────────────────────────────────
            # YOUR CODE HERE
            raise NotImplementedError("TODO MCTS-1: 请实现温度采样")

        return _index_to_move(chosen_idx, board)
