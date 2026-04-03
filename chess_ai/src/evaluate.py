"""
evaluate.py — 模型评估（完整实现）

提供两种评估方式：
  1. vs 随机走法：验证模型是否学会了基本象棋
  2. vs Stockfish（若已安装）：给出相对 ELO 参考

用法:
    python evaluate.py --model checkpoints/sl/best.pt --vs random --games 20
    python evaluate.py --model checkpoints/rl/best.pt --vs stockfish --level 1
"""

import os
import sys
import argparse
import chess
import chess.engine
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import ChessNet, load_checkpoint
from mcts import MCTS
from board import board_to_planes


# ─────────────────────────────────────────────
# 随机走法对手
# ─────────────────────────────────────────────

class RandomPlayer:
    """随机合法走法对手。"""

    def select_move(self, board: chess.Board, **kwargs) -> chess.Move:
        legal = list(board.legal_moves)
        return np.random.choice(legal) if legal else None


# ─────────────────────────────────────────────
# Stockfish 对手
# ─────────────────────────────────────────────

class StockfishPlayer:
    """
    使用 Stockfish 引擎作为对手。

    需要预先安装 Stockfish 并设置路径。
    Windows: 从 https://stockfishchess.org/download/ 下载
    """

    def __init__(self, stockfish_path: str, skill_level: int = 1, move_time: float = 0.1):
        self.stockfish_path = stockfish_path
        self.skill_level = skill_level
        self.move_time = move_time
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
            self._engine.configure({"Skill Level": self.skill_level})
        return self._engine

    def select_move(self, board: chess.Board, **kwargs) -> chess.Move:
        engine = self._get_engine()
        result = engine.play(board, chess.engine.Limit(time=self.move_time))
        return result.move

    def close(self):
        if self._engine:
            self._engine.quit()
            self._engine = None


# ─────────────────────────────────────────────
# MCTS 对手（模型封装）
# ─────────────────────────────────────────────

class MCTSPlayer:
    """我们的 AI 模型，包装为与 RandomPlayer / StockfishPlayer 相同接口。"""

    def __init__(self, net: ChessNet, mcts_config: dict):
        self.mcts = MCTS(net, mcts_config)

    def select_move(self, board: chess.Board, temperature: float = 0) -> chess.Move:
        return self.mcts.select_move(board, temperature=temperature)


# ─────────────────────────────────────────────
# 单局对弈
# ─────────────────────────────────────────────

def play_game(
    white_player,
    black_player,
    max_moves: int = 512,
) -> str:
    """
    让两个玩家对弈一局，返回结果字符串。

    返回:
        "1-0" / "0-1" / "1/2-1/2" / "timeout"
    """
    board = chess.Board()

    for _ in range(max_moves):
        if board.is_game_over():
            break

        if board.turn == chess.WHITE:
            move = white_player.select_move(board)
        else:
            move = black_player.select_move(board)

        if move is None or move not in board.legal_moves:
            # 走法非法 → 认负
            return "1-0" if board.turn == chess.BLACK else "0-1"

        board.push(move)

    if board.is_game_over():
        return board.result()
    return "timeout"  # 超过最大步数，视为平局


# ─────────────────────────────────────────────
# 批量评估
# ─────────────────────────────────────────────

def win_rate_confidence_interval(wins: int, total: int, confidence: float = 0.95) -> tuple:
    """
    ── TODO EVAL-1: 计算胜率的置信区间 (Confidence Interval) ─────────────
    在有限次数的评估比赛中（比如仅仅测 20 局），如果得到模型胜率为 0.6，
    这能否说明它真的比旧模型好？
    
    请根据统计学知识，计算并返回模型胜率区间的上下限。
    
    引导：
      - 虽然简单的正态近似 (Normal approximation)可以计算，但面对极小或极大胜率时可能会失效。
      - 你可以去查阅威尔逊区间 (Wilson score interval) 的原理和公式，以更科学地评价模型能力差距。
    ──────────────────────────────────────────────────────────────────────
    """
    # YOUR CODE HERE
    raise NotImplementedError("TODO EVAL-1: 请实现胜率置信区间的计算")


def evaluate_vs_opponent(
    our_player: MCTSPlayer,
    opponent,
    num_games: int = 20,
    verbose: bool = True,
) -> dict:
    """
    与指定对手对弈多局，统计结果。

    各执白/黑一半。

    返回:
        dict {
            "win": int,
            "draw": int,
            "loss": int,
            "win_rate": float,  # 含平局一半分
            "score": float,     # 总得分 (win=1, draw=0.5, loss=0)
        }
    """
    wins = draws = losses = 0
    half = num_games // 2

    pbar = tqdm(range(num_games), desc="Evaluating") if verbose else range(num_games)

    for i in pbar:
        our_is_white = (i < half)

        if our_is_white:
            white = our_player
            black = opponent
        else:
            white = opponent
            black = our_player

        result = play_game(white, black)

        if result == "1-0":
            if our_is_white:
                wins += 1
            else:
                losses += 1
        elif result == "0-1":
            if our_is_white:
                losses += 1
            else:
                wins += 1
        else:
            draws += 1

        if verbose and hasattr(pbar, "set_postfix"):
            pbar.set_postfix({"W": wins, "D": draws, "L": losses})

    score = wins + 0.5 * draws
    win_rate = score / num_games

    return {
        "win": wins,
        "draw": draws,
        "loss": losses,
        "win_rate": win_rate,
        "score": score,
    }


# ─────────────────────────────────────────────
# 打印或保存棋盘信息
# ─────────────────────────────────────────────

def save_game_as_pgn(board_history: list, result: str, path: str):
    """
    ── TODO EVAL-2: 导出对局游戏记录为 PGN ───────────────────────────────
    为了能够在 Lichess 等网页界面复盘分析我们的模型到底在走些什么怪异着法，
    我们需要将单局游戏的所有对弈步骤串成 .pgn 格式并保存。
    
    引导：
      - 如何使用 chess.pgn.Game() 创建空对局？
      - 怎样在循环中不断使用 node.add_variation(move) 逐步添加走法并建立变例树？
      - 最终怎样将 game 带上 Result 等 header 属性打印写入到文本文件中？
    ──────────────────────────────────────────────────────────────────────
    """
    # YOUR CODE HERE
    raise NotImplementedError("TODO EVAL-2: 请实现对局 PGN 保存逻辑")


def print_board(board: chess.Board, last_move: chess.Move = None):
    """以 Unicode 方式打印棋盘。"""
    print(f"\n  a b c d e f g h")
    for rank in range(7, -1, -1):
        row = f"{rank + 1} "
        for file in range(8):
            sq = chess.square(file, rank)
            piece = board.piece_at(sq)
            if piece:
                row += piece.unicode_symbol() + " "
            else:
                row += ". "
        print(row + f"{rank + 1}")
    print(f"  a b c d e f g h")
    if last_move:
        print(f"  Last move: {last_move.uci()}")
    print(f"  Turn: {'White' if board.turn == chess.WHITE else 'Black'}")


# ─────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate Chess AI")
    parser.add_argument("--model", type=str, required=True, help="模型 checkpoint 路径")
    parser.add_argument("--model_size", type=str, default="medium", help="模型规格")
    parser.add_argument("--vs", type=str, default="random",
                        choices=["random", "stockfish"], help="对手类型")
    parser.add_argument("--games", type=int, default=20, help="评估局数")
    parser.add_argument("--simulations", type=int, default=200, help="MCTS 模拟次数")
    parser.add_argument("--stockfish_path", type=str, default=None,
                        help="Stockfish 二进制路径（vs=stockfish 时需要）")
    parser.add_argument("--stockfish_level", type=int, default=1,
                        help="Stockfish 难度等级 (1-20)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    # 加载模型
    print(f"[Eval] Loading model: {args.model}")
    net = ChessNet(size=args.model_size).to(device)
    load_checkpoint(net, args.model, device=device)
    net.eval()

    mcts_config = {
        "num_simulations": args.simulations,
        "c_puct": 2.0,
        "dirichlet_alpha": 0.3,
        "dirichlet_epsilon": 0.25,
        "temperature": 0,
    }
    our_player = MCTSPlayer(net, mcts_config)

    # 初始化对手
    if args.vs == "random":
        opponent = RandomPlayer()
        opponent_name = "Random"
    elif args.vs == "stockfish":
        if not args.stockfish_path:
            print("Error: 使用 stockfish 时需要指定 --stockfish_path")
            return
        opponent = StockfishPlayer(args.stockfish_path, skill_level=args.stockfish_level)
        opponent_name = f"Stockfish(level={args.stockfish_level})"
    else:
        raise ValueError(f"Unknown opponent: {args.vs}")

    # 评估
    print(f"\n[Eval] Our model vs {opponent_name} — {args.games} games")
    results = evaluate_vs_opponent(our_player, opponent, num_games=args.games)

    print(f"\n{'='*50}")
    print(f"Results vs {opponent_name}:")
    print(f"  Win:  {results['win']}")
    print(f"  Draw: {results['draw']}")
    print(f"  Loss: {results['loss']}")
    print(f"  Win rate: {results['win_rate']:.3f} ({results['score']}/{args.games})")
    print(f"{'='*50}")

    if hasattr(opponent, "close"):
        opponent.close()


if __name__ == "__main__":
    main()
