"""
self_play.py — 自对弈数据生成

让模型与自身对弈，生成 (board_planes, mcts_pi, value) 格式的训练数据，
供 RL 阶段使用。

每局游戏流程：
    1. 初始化棋盘
    2. 循环：
        a. 用 MCTS 搜索，得到走法概率分布 π
        b. 根据温度策略采样走法
        c. 记录 (planes, π, ?)  ← value 暂为 None，游戏结束后再填充
        d. 执行走法，更新棋盘
    3. 游戏结束后：
        a. 确定 result（+1/-1/0）
        b. 回填每步的 value（从当前方视角）

生成的数据将存入 RL Replay Buffer。
"""

import chess
import numpy as np
from typing import List, Tuple, Optional

from board import board_to_planes
from mcts import MCTS


# ─────────────────────────────────────────────
# 单局自对弈
# ─────────────────────────────────────────────

def play_one_game(
    mcts: MCTS,
    config: dict,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """
    用 MCTS 进行一局完整的自对弈，返回训练样本。

    参数:
        mcts:   MCTS 搜索器（已包含神经网络）
        config: rl_config.yaml 中的 self_play 和 mcts 部分

    返回:
        samples: list of (board_planes, mcts_pi, value)
            - board_planes: (17, 8, 8) float32
            - mcts_pi:      (NUM_MOVES,) float32，MCTS 访问次数归一化后的概率
            - value:        float，从当前方（走棋方）视角

    ── TODO H: 实现自对弈主循环 ─────────────────────────────────────────
    以下是算法骨架，请补全标注的部分：

    ```
    board = chess.Board()
    trajectory = []   # 存 (planes, mcts_pi, color)，color 用于最后填 value
    step = 0
    max_steps = config.get("max_game_length", 512)
    temp_threshold = config["mcts"].get("temp_threshold", 30)

    while not board.is_game_over() and step < max_steps:
        # 1. 获取当前棋盘的 plane 编码
        planes = ...

        # 2. 确定当前温度
        #    step < temp_threshold 时用 temperature=1.0（探索）
        #    否则用 temperature=0（贪心）
        temperature = ...

        # 3. 用 MCTS 获取走法概率
        pi = mcts.get_policy(board, add_noise=True)

        # 4. 根据温度采样走法（提示：mcts.select_move 或直接从 pi 采样）
        move = ...

        # 5. 记录当前步的信息
        trajectory.append((planes, pi, board.turn))

        # 6. 执行走法
        board.push(move)
        step += 1

    # 游戏结束后，确定结果
    result = ...  # 从 board.outcome() 或 board.result() 获取

    # 7. 回填 value：将绝对结果转换为每步当前方视角
    samples = []
    for planes, pi, color in trajectory:
        # value = result 若 color == chess.WHITE 否则 -result
        value = ...
        samples.append((planes, pi, value))

    return samples
    ```

    提示：
      - board.outcome() 返回 None（游戏未结束）或 chess.Outcome 对象
      - chess.Outcome.winner: chess.WHITE / chess.BLACK / None（平局）
      - board.result()：返回 "1-0", "0-1", "1/2-1/2", "*"
    ──────────────────────────────────────────────────────────────────
    """
    # YOUR CODE HERE
    raise NotImplementedError("TODO H: 请实现 play_one_game")


# ─────────────────────────────────────────────
# 批量自对弈
# ─────────────────────────────────────────────

def generate_self_play_data(
    mcts: MCTS,
    config: dict,
    num_games: int,
    verbose: bool = True,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """
    进行多局自对弈，汇总所有训练样本。

    参数:
        mcts:      MCTS 搜索器
        config:    rl_config yaml 内容
        num_games: 本轮生成的对局数
        verbose:   是否打印进度

    返回:
        所有位置的训练样本列表（已打乱顺序）
    """
    from tqdm import tqdm

    all_samples = []

    pbar = tqdm(range(num_games), desc="  Self-play") if verbose else range(num_games)
    wins = draws = losses = 0

    for _ in pbar:
        samples = play_one_game(mcts, config)
        all_samples.extend(samples)

        # 统计对局结果（用最后一步的 value 推断）
        if samples:
            last_value = samples[-1][2]  # 最后一步当前方的 value
            if last_value > 0:
                wins += 1
            elif last_value < 0:
                losses += 1
            else:
                draws += 1

        if verbose and hasattr(pbar, "set_postfix"):
            pbar.set_postfix({
                "positions": len(all_samples),
                "W/D/L": f"{wins}/{draws}/{losses}",
            })

    # 打乱顺序（减少相关性）
    indices = np.random.permutation(len(all_samples))
    all_samples = [all_samples[i] for i in indices]

    if verbose:
        print(f"  Generated {len(all_samples)} positions from {num_games} games "
              f"(W/D/L: {wins}/{draws}/{losses})")

    return all_samples


# ─────────────────────────────────────────────
# Replay Buffer（循环缓冲区）
# ─────────────────────────────────────────────

class ReplayBuffer:
    """
    固定容量的循环 Replay Buffer，用于存储自对弈数据。

    当 buffer 满时，最旧的数据被覆盖（FIFO）。

    属性:
        max_size:   最大容量（按位置计）
        planes:     (max_size, 17, 8, 8)
        policies:   (max_size, NUM_MOVES)
        values:     (max_size,)
        size:       当前有效数据量
        ptr:        写入指针
    """

    def __init__(self, max_size: int):
        from board import NUM_MOVES, NUM_CHANNELS
        self.max_size = max_size
        self.size = 0
        self.ptr = 0

        # 用 None 延迟初始化（第一次 push 时按实际 shape 分配）
        self._planes = None
        self._policies = None
        self._values = None
        self._num_moves = NUM_MOVES
        self._num_channels = NUM_CHANNELS

    def _maybe_init(self, planes_shape, policy_shape):
        """延迟初始化存储数组。"""
        if self._planes is None:
            self._planes = np.zeros((self.max_size, *planes_shape), dtype=np.float32)
            self._policies = np.zeros((self.max_size, *policy_shape), dtype=np.float32)
            self._values = np.zeros(self.max_size, dtype=np.float32)

    def push(self, samples: List[Tuple[np.ndarray, np.ndarray, float]]) -> None:
        """将一批样本写入 buffer。"""
        for planes, pi, value in samples:
            self._maybe_init(planes.shape, pi.shape)
            self._planes[self.ptr] = planes
            self._policies[self.ptr] = pi
            self._values[self.ptr] = value
            self.ptr = (self.ptr + 1) % self.max_size
            self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        从 buffer 中随机采样一个 mini-batch。

        返回:
            planes:   (B, 17, 8, 8)
            policies: (B, NUM_MOVES)
            values:   (B,)
        """
        assert self.size >= batch_size, (
            f"Buffer 中只有 {self.size} 个样本，但需要 {batch_size}")

        idx = np.random.choice(self.size, size=batch_size, replace=False)
        return (
            self._planes[idx],
            self._policies[idx],
            self._values[idx],
        )

    def __len__(self) -> int:
        return self.size

    def save(self, path: str) -> None:
        """持久化保存到 .npz 文件。"""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez_compressed(
            path,
            planes=self._planes[:self.size],
            policies=self._policies[:self.size],
            values=self._values[:self.size],
            size=self.size,
            ptr=self.ptr,
        )
        print(f"[Buffer] Saved {self.size} samples to {path}")

    def load(self, path: str) -> None:
        """从 .npz 文件恢复。"""
        data = np.load(path)
        n = int(data["size"])
        self._maybe_init(data["planes"].shape[1:], data["policies"].shape[1:])
        self._planes[:n] = data["planes"]
        self._policies[:n] = data["policies"]
        self._values[:n] = data["values"]
        self.size = n
        self.ptr = int(data["ptr"])
        print(f"[Buffer] Loaded {self.size} samples from {path}")
