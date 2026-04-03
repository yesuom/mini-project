"""
dataset.py — PGN 数据解析与 Dataset 构建（完整实现）

将棋局 PGN 文件解析为神经网络训练所需的三元组：
    (board_planes, policy_target, value_target)

其中:
    board_planes:   (17, 8, 8) float32 — 棋盘状态编码
    policy_target:  (NUM_MOVES,) float32 — 走法 one-hot（SL 用）
    value_target:   float32 — 对局结果，从当前方视角 {+1, -1, 0}
"""

import os
import chess
import chess.pgn
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional
from tqdm import tqdm

from board import board_to_planes, _move_to_index, NUM_MOVES


# ─────────────────────────────────────────────
# 结果解析
# ─────────────────────────────────────────────

def parse_result(result_str: str) -> float:
    """
    将 PGN 对局结果字符串转换为 float。

    参数:
        result_str: "1-0", "0-1", "1/2-1/2", "*"

    返回:
        1.0 (白赢), -1.0 (黑赢), 0.0 (平局或未知)
    """
    if result_str == "1-0":
        return 1.0
    elif result_str == "0-1":
        return -1.0
    else:
        return 0.0  # 平局或未完成


def result_from_current_player(result: float, color: chess.Color) -> float:
    """
    将绝对结果（白方视角）转换为当前方视角的价值。

    参数:
        result: 白方视角结果（+1/-1/0）
        color:  当前走棋方（chess.WHITE / chess.BLACK）

    返回:
        从 color 方视角看的价值
    """
    if color == chess.WHITE:
        return result
    else:
        return -result


# ─────────────────────────────────────────────
# 单局 PGN 解析
# ─────────────────────────────────────────────

def parse_game(
    game: chess.pgn.Game,
    max_moves: int = 512,
) -> List[Tuple[np.ndarray, int, float]]:
    """
    将一局 PGN 游戏解析为训练样本列表。

    参数:
        game:      chess.pgn.Game 对象
        max_moves: 最大解析步数（跳过过长的对局）

    返回:
        List of (board_planes, move_index, value_target)
        - board_planes: (17, 8, 8)
        - move_index:   int，走法在走法空间中的索引
        - value_target: float，从当前方视角 ∈ {-1, 0, 1}
    """
    result_str = game.headers.get("Result", "*")
    result = parse_result(result_str)

    samples = []
    board = game.board()

    for i, move in enumerate(game.mainline_moves()):
        if i >= max_moves:
            break

        # 跳过非法走法（数据质量保护）
        if move not in board.legal_moves:
            break

        # ── TODO DS-1: 样本截断与数据质量过滤 ────────────────────────────
        # 在真实的大规模对弈数据中，很多样本可能会严重引入噪声。
        # 请在这里仔细思考并实现一定的过滤策略，例如：
        #   - 发现游戏结局为未完成（'*'）时该怎么做？
        #   - 当对局步数太长（比如 > 150步），到了极其枯燥的残局，是否还值得继续采入此状态？
        #
        # 引导：你可以根据自己的理解在此添加对噪声样本的丢弃策略。
        # ──────────────────────────────────────────────────────────────────

        try:
            # 编码当前棋盘状态
            planes = board_to_planes(board)

            # 走法索引
            move_idx = _move_to_index(move, board)
            if not (0 <= move_idx < NUM_MOVES):
                board.push(move)
                continue

            # 当前方视角的对局结果
            value = result_from_current_player(result, board.turn)

            samples.append((planes, move_idx, value))

        except (ValueError, IndexError, NotImplementedError):
            # 跳过编码失败的位置
            pass

        board.push(move)

    return samples


# ─────────────────────────────────────────────
# 批量 PGN 文件解析
# ─────────────────────────────────────────────

def load_pgn_samples(
    pgn_path: str,
    max_games: int = 10000,
    min_elo: int = 0,
    verbose: bool = True,
) -> List[Tuple[np.ndarray, int, float]]:
    """
    从 PGN 文件中加载训练样本。

    参数:
        pgn_path:  PGN 文件路径
        max_games: 最多读取多少局
        min_elo:   跳过双方 ELO 低于此值的对局（0 不过滤）
        verbose:   是否显示进度条

    返回:
        所有位置的 (planes, move_idx, value) 列表
    """
    all_samples = []
    game_count = 0

    with open(pgn_path, "r", errors="ignore") as f:
        pbar = tqdm(total=max_games, desc="Loading games") if verbose else None

        while game_count < max_games:
            game = chess.pgn.read_game(f)
            if game is None:
                break

            # ELO 过滤
            if min_elo > 0:
                try:
                    white_elo = int(game.headers.get("WhiteElo", 0))
                    black_elo = int(game.headers.get("BlackElo", 0))
                    if white_elo < min_elo or black_elo < min_elo:
                        continue
                except ValueError:
                    continue

            # 跳过未完成对局
            if game.headers.get("Result", "*") == "*":
                continue

            samples = parse_game(game)
            all_samples.extend(samples)
            game_count += 1

            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()

    if verbose:
        print(f"Loaded {game_count} games → {len(all_samples)} positions")

    return all_samples


# ─────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────

class ChessDataset(Dataset):
    """
    PyTorch Dataset，封装棋局训练样本。

    每个样本：
        planes:        (17, 8, 8) float32 tensor
        policy_target: (NUM_MOVES,) float32 tensor，走法 one-hot
        value_target:  () float32 tensor，标量

    用法:
        dataset = ChessDataset.from_pgn("games.pgn", max_games=50000)
        loader = DataLoader(dataset, batch_size=256, shuffle=True)
    """

    def __init__(self, samples: List[Tuple[np.ndarray, int, float]]):
        self.planes = []
        self.policies = []
        self.values = []

        for planes, move_idx, value in samples:
            self.planes.append(planes)

            # 构造 one-hot policy target
            policy = np.zeros(NUM_MOVES, dtype=np.float32)
            policy[move_idx] = 1.0
            self.policies.append(policy)

            self.values.append(np.float32(value))

        # 转换为 numpy 数组以节省内存
        self.planes = np.stack(self.planes, axis=0)    # (N, 17, 8, 8)
        self.policies = np.stack(self.policies, axis=0) # (N, NUM_MOVES)
        self.values = np.array(self.values, dtype=np.float32)  # (N,)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        planes = self.planes[idx]
        policy = self.policies[idx]
        value = self.values[idx]

        # ── TODO DS-2: 棋盘的几何空间数据增强 (Data Augmentation) ──────────
        # 回忆图像识别里的翻转操作（如水平/垂直镜像）。
        # 在国际象棋中，将整个棋盘进行左右镜像翻转，是不是也能构成一局合法的象棋对弈状态？
        # 它的局面价值 (value) 会改变吗？它对应的走法标签 (policy) 需要作何种等价变换？
        #
        # 引导：
        #   - 只有当你确信可以写出与其配套的对 policy 标签的翻转映射规律时，才应该完成这一增强。
        #   - 建议在主体训练跑通熟练以后再来挑战。
        # ──────────────────────────────────────────────────────────────────

        planes = torch.from_numpy(planes)
        policy = torch.from_numpy(self.policies[idx])
        value = torch.tensor(self.values[idx])
        return planes, policy, value

    @classmethod
    def from_pgn(
        cls,
        pgn_path: str,
        max_games: int = 50000,
        min_elo: int = 2000,
        cache_path: Optional[str] = None,
    ) -> "ChessDataset":
        """
        工厂方法：从 PGN 文件创建 Dataset，支持 numpy 缓存。

        参数:
            pgn_path:   PGN 文件路径
            max_games:  最多加载多少局
            min_elo:    最低 ELO 过滤
            cache_path: 若指定，则将处理好的 numpy 数组保存到此路径（.npz），
                        下次直接加载缓存跳过解析
        """
        if cache_path and os.path.exists(cache_path):
            print(f"[Dataset] Loading from cache: {cache_path}")
            # ── TODO DS-3(a): PGN 数据缓存加载机制 ─────────────────────────────
            # 数据集从 PGN 语料解析非常缓慢。请从 cache_path 中把数据无缝加载到内存中。
            # 引导：使用 numpy 的什么方法可以直接读取之前保存的 .npz 文件内容并实例化？
            # ──────────────────────────────────────────────────────────────────
            # YOUR CODE HERE
            raise NotImplementedError("TODO DS-3(a): 请实现缓存加载")

        samples = load_pgn_samples(pgn_path, max_games=max_games, min_elo=min_elo)
        instance = cls(samples)

        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            # ── TODO DS-3(b): PGN 数据缓存保存机制 ─────────────────────────────
            # 引导：使用 numpy 保存为高效的压缩格式
            # ──────────────────────────────────────────────────────────────────
            # YOUR CODE HERE
            raise NotImplementedError("TODO DS-3(b): 请实现缓存保存")
            print(f"[Dataset] Saved cache to: {cache_path}")

        return instance

    @classmethod
    def from_self_play(
        cls,
        samples: List[Tuple[np.ndarray, np.ndarray, float]],
    ) -> "ChessDataset":
        """
        从自对弈生成的数据创建 Dataset（RL 阶段使用）。

        参数:
            samples: list of (planes, mcts_pi, value)
                     其中 mcts_pi 已是 (NUM_MOVES,) 概率向量（非 one-hot）
        """
        instance = cls.__new__(cls)
        planes_list, pi_list, v_list = zip(*samples)
        instance.planes = np.stack(planes_list, axis=0)
        instance.policies = np.stack(pi_list, axis=0)
        instance.values = np.array(v_list, dtype=np.float32)
        return instance


# ─────────────────────────────────────────────
# 快速验证
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python dataset.py <path_to.pgn> [max_games]")
        sys.exit(1)

    pgn_path = sys.argv[1]
    max_games = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    dataset = ChessDataset.from_pgn(pgn_path, max_games=max_games, min_elo=0)
    print(f"Dataset size: {len(dataset)}")

    planes, policy, value = dataset[0]
    print(f"  planes shape: {planes.shape}")
    print(f"  policy shape: {policy.shape}, sum={policy.sum():.3f}")
    print(f"  value: {value.item():.1f}")

    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    batch_planes, batch_policy, batch_value = next(iter(loader))
    print(f"Batch shapes: {batch_planes.shape}, {batch_policy.shape}, {batch_value.shape}")
