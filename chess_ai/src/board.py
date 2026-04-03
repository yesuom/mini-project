"""
board.py — 棋盘状态编码模块

将 python-chess 的 chess.Board 对象编码为神经网络可接受的 tensor。

AlphaZero 原版使用 8帧历史 (119通道)，本项目简化为单帧 (17通道)：

通道分配 (Channel Layout):
  [0]      : 当前方 Pawn 的位置
  [1]      : 当前方 Knight
  [2]      : 当前方 Bishop
  [3]      : 当前方 Rook
  [4]      : 当前方 Queen
  [5]      : 当前方 King
  [6]      : 对方 Pawn
  [7]      : 对方 Knight
  [8]      : 对方 Bishop
  [9]      : 对方 Rook
  [10]     : 对方 Queen
  [11]     : 对方 King
  [12]     : 当前方颜色（全1=白方走，全0=黑方走）
  [13]     : 白方王车易位权限（全1=有权限，全0=无权限）
             （短易位在高位比特，长易位在低位比特，可简化为全局flag）
  [14]     : 黑方王车易位权限
  [15]     : En passant 目标列（若有，该列全1；否则全0）
  [16]     : 50步规则计数（归一化到 [0,1]，即 halfmove_clock / 100）

所有通道的 shape 均为 (8, 8)，float32 类型。
最终输出 shape: (17, 8, 8)
"""

import chess
import numpy as np

# ─────────────────────────────────────────────
# 常量定义
# ─────────────────────────────────────────────

NUM_CHANNELS = 17
BOARD_SIZE = 8

# chess.PIECE_TYPES 顺序: PAWN=1, KNIGHT=2, BISHOP=3, ROOK=4, QUEEN=5, KING=6
# 我们用 0-based 索引映射到通道 0-5
PIECE_TO_CHANNEL = {
    chess.PAWN:   0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK:   3,
    chess.QUEEN:  4,
    chess.KING:   5,
}


# ─────────────────────────────────────────────
# 核心编码函数
# ─────────────────────────────────────────────

def board_to_planes(board: chess.Board) -> np.ndarray:
    """
    将 chess.Board 对象编码为 (17, 8, 8) 的 float32 numpy 数组。

    参数:
        board: 当前棋盘状态

    返回:
        planes: shape (17, 8, 8), dtype float32

    棋盘坐标约定:
        - 行 (rank): 0 = rank 1 (白方底行), 7 = rank 8
        - 列 (file): 0 = a 列, 7 = h 列
        - square 索引: chess.square(file, rank) 或直接 0~63
        - planes[channel, rank, file]
    """
    planes = np.zeros((NUM_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    current_color = board.turn        # chess.WHITE or chess.BLACK
    opponent_color = not current_color

    # ── TODO 1: 编码棋子位置 (通道 0-11) ──────────────────────────────────
    # 提示：
    #   - 遍历 PIECE_TO_CHANNEL.items() 获取每种棋子类型及其对应通道
    #   - 使用 board.pieces(piece_type, color) 获取某颜色某类棋子的 SquareSet
    #   - 对于每个 square，用 chess.square_rank(sq) 和 chess.square_file(sq)
    #     定位到 planes[channel, rank, file]
    #   - 当前方棋子 → 通道 offset=0；对方棋子 → 通道 offset=6
    #
    # YOUR CODE HERE
    raise NotImplementedError("TODO 1: 请实现棋子位置编码（通道 0-11）")

    # ── TODO 2: 编码当前方颜色 (通道 12) ──────────────────────────────────
    # 提示：若 current_color == chess.WHITE，全填 1.0；否则全填 0.0
    #
    # YOUR CODE HERE
    raise NotImplementedError("TODO 2: 请实现颜色通道编码（通道 12）")

    # ── TODO 3: 编码王车易位权限 (通道 13, 14) ────────────────────────────
    # 提示：
    #   - board.has_kingside_castling_rights(chess.WHITE) → bool
    #   - board.has_queenside_castling_rights(chess.WHITE) → bool
    #   - 若白方有任意易位权限，通道 13 全填 1.0
    #   - 若黑方有任意易位权限，通道 14 全填 1.0
    #   （更精细的实现可以用两个bit分别表示两种易位，但全局flag已经足够）
    #
    # YOUR CODE HERE
    raise NotImplementedError("TODO 3: 请实现王车易位通道编码（通道 13-14）")

    # ── TODO 4: 编码 En Passant 目标列 (通道 15) ──────────────────────────
    # 提示：
    #   - board.ep_square 若非 None，表示当前可以吃过路兵的目标格子
    #   - chess.square_file(board.ep_square) 获取该格的列
    #   - 将该列所有行都设为 1.0（即 planes[15, :, file] = 1.0）
    #
    # YOUR CODE HERE
    raise NotImplementedError("TODO 4: 请实现 En Passant 通道编码（通道 15）")

    # ── TODO 5: 编码 50步规则计数 (通道 16) ───────────────────────────────
    # 提示：
    #   - board.halfmove_clock 是当前的半步计数（0~100）
    #   - 归一化：将其除以 100 后全填到通道 16
    #
    # YOUR CODE HERE
    raise NotImplementedError("TODO 5: 请实现 50步规则通道编码（通道 16）")

    return planes


# ─────────────────────────────────────────────
# 走法编码 (Move Encoding)
# ─────────────────────────────────────────────
#
# AlphaZero 的走法空间：将每个可能的走法映射到 [0, 1967] 的整数索引。
# 编码方案：8×8×(56+8+9) = 8×8×73 = 4672
# 但我们使用常见简化方案：1968 维（避免部分复杂特殊走法的边界情况）
#
# 这里提供了完整的 UCI → index / index → UCI 映射工具。
# 你不需要修改这部分。

# 方向偏移 (文件增量, 行增量)：8个滑动方向 + 骑士8个方向
QUEEN_DIRS = [
    (0, 1), (0, -1), (1, 0), (-1, 0),   # 直线
    (1, 1), (1, -1), (-1, 1), (-1, -1), # 斜线
]
KNIGHT_DELTAS = [
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
]
UNDERPROMOTIONS = [chess.KNIGHT, chess.BISHOP, chess.ROOK]  # 升变为非后

NUM_MOVES = 4672  # AlphaZero 原版走法空间大小


def _move_to_index(move: chess.Move, board: chess.Board) -> int:
    """
    将一个 chess.Move 编码为 [0, NUM_MOVES-1] 的整数索引。

    编码格式 (平面索引 × 64 + from_square):
      - Queen-like moves: 8方向 × 7距离 = 56个平面 (平面 0-55)
      - Knight moves: 8平面 (平面 56-63)
      - Underpromotions: 3种棋子 × 3方向 = 9平面 (平面 64-72)

    参数:
        move: 走法对象（包含 from_square, to_square, promotion 字段）
        board: 当前棋盘（用于获取当前方颜色，以处理升变方向）

    返回:
        index: 整数，范围 [0, NUM_MOVES-1]

    注意：升变为 Queen 被编码为普通走法（在 Queen-like 平面中）。
    """
    from_sq = move.from_square
    to_sq = move.to_square
    from_file = chess.square_file(from_sq)
    from_rank = chess.square_rank(from_sq)
    to_file = chess.square_file(to_sq)
    to_rank = chess.square_rank(to_sq)

    df = to_file - from_file
    dr = to_rank - from_rank

    # Knight moves
    if (df, dr) in KNIGHT_DELTAS:
        plane = 56 + KNIGHT_DELTAS.index((df, dr))
        return plane * 64 + from_sq

    # Underpromotion (升变为非后)
    if move.promotion is not None and move.promotion != chess.QUEEN:
        piece_idx = UNDERPROMOTIONS.index(move.promotion)
        # 升变方向：-1（左斜），0（直前），+1（右斜）
        dir_idx = df + 1  # maps {-1,0,1} to {0,1,2}
        plane = 64 + piece_idx * 3 + dir_idx
        return plane * 64 + from_sq

    # Queen-like moves (包括升变为 Queen)
    dist = max(abs(df), abs(dr))
    norm_df = df // dist if df != 0 else 0
    norm_dr = dr // dist if dr != 0 else 0
    dir_idx = QUEEN_DIRS.index((norm_df, norm_dr))
    plane = dir_idx * 7 + (dist - 1)
    return plane * 64 + from_sq


def _index_to_move(index: int, board: chess.Board) -> chess.Move:
    """
    将走法索引还原为 chess.Move 对象。

    这是 _move_to_index 的逆操作，用于在 MCTS 中从 policy 向量
    中采样并还原具体走法。

    参数:
        index: 走法索引，范围 [0, NUM_MOVES-1]
        board: 当前棋盘（用于确认合法性和升变颜色）

    返回:
        move: chess.Move 对象

    注意：返回的 move 可能不合法（如来自掩码后的 policy），
          调用方应先通过 board.legal_moves 过滤。
    """
    plane = index // 64
    from_sq = index % 64
    from_file = chess.square_file(from_sq)
    from_rank = chess.square_rank(from_sq)

    if plane < 56:
        # Queen-like
        dir_idx = plane // 7
        dist = (plane % 7) + 1
        df, dr = QUEEN_DIRS[dir_idx]
        to_file = from_file + df * dist
        to_rank = from_rank + dr * dist
        to_sq = chess.square(to_file, to_rank)
        # 检查是否为升变到 Queen（白方到 rank 7，或黑方到 rank 0）
        promotion = None
        if board.turn == chess.WHITE and to_rank == 7:
            piece = board.piece_at(from_sq)
            if piece and piece.piece_type == chess.PAWN:
                promotion = chess.QUEEN
        elif board.turn == chess.BLACK and to_rank == 0:
            piece = board.piece_at(from_sq)
            if piece and piece.piece_type == chess.PAWN:
                promotion = chess.QUEEN
        return chess.Move(from_sq, to_sq, promotion=promotion)

    elif plane < 64:
        # Knight
        delta = KNIGHT_DELTAS[plane - 56]
        to_file = from_file + delta[0]
        to_rank = from_rank + delta[1]
        to_sq = chess.square(to_file, to_rank)
        return chess.Move(from_sq, to_sq)

    else:
        # Underpromotion
        plane -= 64
        piece_idx = plane // 3
        dir_idx = plane % 3
        promotion = UNDERPROMOTIONS[piece_idx]
        df = dir_idx - 1  # {0,1,2} -> {-1,0,1}
        dr = 1 if board.turn == chess.WHITE else -1
        to_file = from_file + df
        to_rank = from_rank + dr
        to_sq = chess.square(to_file, to_rank)
        return chess.Move(from_sq, to_sq, promotion=promotion)


def get_legal_move_mask(board: chess.Board) -> np.ndarray:
    """
    返回当前局面下合法走法的 mask，shape (NUM_MOVES,)，dtype bool。

    True 表示该索引对应的走法在当前局面是合法的。
    用于在 MCTS 中屏蔽非法走法（将其 policy 概率设为 0）。
    """
    mask = np.zeros(NUM_MOVES, dtype=bool)
    for move in board.legal_moves:
        try:
            idx = _move_to_index(move, board)
            if 0 <= idx < NUM_MOVES:
                mask[idx] = True
        except (ValueError, IndexError):
            pass
    return mask


# ─────────────────────────────────────────────
# 调试工具
# ─────────────────────────────────────────────

def planes_summary(planes: np.ndarray) -> None:
    """打印各通道的激活情况（调试用）。"""
    channel_names = [
        "My Pawn", "My Knight", "My Bishop", "My Rook", "My Queen", "My King",
        "Op Pawn", "Op Knight", "Op Bishop", "Op Rook", "Op Queen", "Op King",
        "Color", "Castle-W", "Castle-B", "En Passant", "50-step"
    ]
    print(f"Board planes shape: {planes.shape}")
    for i, name in enumerate(channel_names):
        count = planes[i].sum()
        print(f"  Channel {i:2d} [{name:12s}]: sum={count:.2f}")
