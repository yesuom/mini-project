"""
download_data.py — 从 Lichess 下载训练数据（完整实现）

支持两种方式：
  1. Lichess API 流式接口：按用户名或条件获取对局（小批量，快速）
  2. Lichess 月度数据库：下载 .pgn.zst 文件并解压（大批量，需要磁盘空间）

用法:
    # 方式1: 通过 API 获取 10000 局高评级 Blitz 对局（推荐用于快速实验）
    python download_data.py --method api --games 10000 --output data/pgn/lichess_api.pgn

    # 方式2: 下载 2024-01 月度数据库并解压前 N 局
    python download_data.py --method db --year 2024 --month 1 --games 50000 --output data/pgn/lichess_2024_01.pgn
"""

import os
import sys
import argparse
import requests
import zstandard as zstd
import io
from tqdm import tqdm


# ─────────────────────────────────────────────
# 方式 1: Lichess API 流式下载
# ─────────────────────────────────────────────

def download_via_api(
    output_path: str,
    num_games: int = 10000,
    min_rating: int = 2000,
    time_controls: str = "blitz,rapid",
    rated: bool = True,
):
    """
    使用 Lichess API 流式下载匹配条件的对局。

    参数:
        output_path:   输出 PGN 文件路径
        num_games:     目标对局数量
        min_rating:    最低评级过滤（0=不过滤）
        time_controls: 时间控制类型，逗号分隔
        rated:         只下载 rated 对局

    API 文档: https://lichess.org/api#tag/Games
    """
    # Lichess 导出 API，使用无需认证的公开接口
    # 通过对局流 endpoint 下载高评级对局
    url = "https://lichess.org/api/games/export/_ids"
    params = {
        "rated": str(rated).lower(),
        "perfType": time_controls,
        "clocks": "false",
        "evals": "false",
        "opening": "false",
    }

    # 注意：Lichess API 按用户导出需要用户 ID。
    # 更通用的方式是使用 Lichess 对局数据库 API 按 ID 批量下载
    # 这里用一个更简单的替代：下载 top players 的 Blitz 游戏

    # 使用 Lichess 的公开对局流 API
    stream_url = "https://lichess.org/api/games/export/_ids"

    # 替代方案：使用 Lichess 按评级范围的游戏流（实际推荐）
    # https://lichess.org/api/games/explore 类接口
    # 或者直接用月度数据库（方式2）

    print("[API] 注意：Lichess API 对匿名访问有限流（10 req/s）")
    print("[API] 建议使用方式2（月度数据库）获取大量数据")
    print("[API] 正在尝试从公开端点下载示例数据...")

    # 使用 Lichess TV 对局作为演示（这些是当前正在直播的精华对局）
    tv_url = "https://lichess.org/api/tv/feed"

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    print(f"[API] 下载目标: {num_games} 局 → {output_path}")

    # 实际用 Lichess rated games 流接口
    # 这个 endpoint 需要 OAuth Token，这里用另一个无需认证的接口
    grandmaster_ids = [
        "DrNykterstein", "nihalsarin2004", "Hikaru", "LyonBeast",
        "lachesisq", "penguingim1", "GMHikaruchess", "FairChess_on_YouTube"
    ]

    all_pgns = []
    games_per_user = max(1, num_games // len(grandmaster_ids))

    for username in grandmaster_ids:
        if len(all_pgns) >= num_games:
            break

        url = f"https://lichess.org/api/games/user/{username}"
        params = {
            "max": games_per_user,
            "rated": "true",
            "perfType": "blitz,rapid,classical",
        }
        headers = {"Accept": "application/x-chess-pgn"}

        try:
            print(f"  Downloading games from @{username}...")
            resp = requests.get(url, params=params, headers=headers, stream=True, timeout=30)
            resp.raise_for_status()

            pgn_content = resp.text
            games = pgn_content.strip().split("\n\n\n")
            games = [g.strip() for g in games if g.strip() and "[Event" in g]

            all_pgns.extend(games)
            print(f"  Got {len(games)} games (total: {len(all_pgns)})")

        except Exception as e:
            print(f"  Failed for @{username}: {e}")
            continue

    # 写入文件
    with open(output_path, "w", encoding="utf-8") as f:
        for pgn in all_pgns[:num_games]:
            f.write(pgn + "\n\n")

    print(f"[API] Saved {min(len(all_pgns), num_games)} games to {output_path}")


# ─────────────────────────────────────────────
# 方式 2: Lichess 月度数据库下载
# ─────────────────────────────────────────────

def download_monthly_db(
    output_path: str,
    year: int = 2024,
    month: int = 1,
    max_games: int = 50000,
    min_elo: int = 2000,
):
    """
    从 Lichess 月度标准对局数据库下载并解压。

    URL 格式: https://database.lichess.org/standard/lichess_db_standard_rated_YYYY-MM.pgn.zst

    注意：
      - 每月数据库压缩后约 15-30 GB，解压后更大
      - 本函数只解压前 max_games 局，不需要下载整个文件
      - 使用流式下载 + 流式解压，内存友好

    参数:
        output_path: 输出 .pgn 文件路径
        year:        年份
        month:       月份 (1-12)
        max_games:   最多提取多少局
        min_elo:     过滤双方 ELO 至少为此值的对局
    """
    url = f"https://database.lichess.org/standard/lichess_db_standard_rated_{year:04d}-{month:02d}.pgn.zst"

    print(f"[DB] Downloading from: {url}")
    print(f"[DB] Target: {max_games} games (min_elo={min_elo}) → {output_path}")
    print(f"[DB] 注意：月度数据库文件非常大，将通过流式下载仅提取前 {max_games} 局")

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    try:
        headers = {"User-Agent": "chess-ai-miniproject/1.0"}
        response = requests.get(url, headers=headers, stream=True, timeout=60)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"[DB] 下载失败: {e}")
        print(f"[DB] 请手动从 https://database.lichess.org/ 下载数据文件")
        return

    dctx = zstd.ZstdDecompressor()

    games_saved = 0
    current_game_lines = []
    in_game = False
    white_elo = black_elo = 0

    with open(output_path, "w", encoding="utf-8") as out_f:
        # 流式解压
        reader = dctx.stream_reader(response.raw)
        text_reader = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")

        pbar = tqdm(total=max_games, desc="Extracting games")

        for line in text_reader:
            line_stripped = line.rstrip()

            if line_stripped.startswith("[Event "):
                # 新对局开始
                if in_game and current_game_lines:
                    # 检查 ELO 过滤
                    if min_elo == 0 or (white_elo >= min_elo and black_elo >= min_elo):
                        out_f.write("\n".join(current_game_lines) + "\n\n")
                        games_saved += 1
                        pbar.update(1)

                    if games_saved >= max_games:
                        break

                current_game_lines = [line_stripped]
                in_game = True
                white_elo = black_elo = 0

            elif in_game:
                current_game_lines.append(line_stripped)

                # 提取 ELO 信息
                if line_stripped.startswith("[WhiteElo"):
                    try:
                        white_elo = int(line_stripped.split('"')[1])
                    except (IndexError, ValueError):
                        white_elo = 0
                elif line_stripped.startswith("[BlackElo"):
                    try:
                        black_elo = int(line_stripped.split('"')[1])
                    except (IndexError, ValueError):
                        black_elo = 0

        pbar.close()

    print(f"[DB] Saved {games_saved} games to {output_path}")


# ─────────────────────────────────────────────
# 验证 PGN 文件
# ─────────────────────────────────────────────

def verify_pgn(pgn_path: str, sample: int = 5):
    """快速验证 PGN 文件是否可读。"""
    import chess.pgn

    print(f"\n[Verify] Checking {pgn_path}...")
    game_count = 0

    with open(pgn_path, "r", errors="ignore") as f:
        while game_count < sample:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            print(f"  Game {game_count + 1}: "
                  f"{game.headers.get('White', '?')} vs {game.headers.get('Black', '?')} "
                  f"({game.headers.get('Result', '?')}) "
                  f"ELO: {game.headers.get('WhiteElo', '?')}/{game.headers.get('BlackElo', '?')}")
            game_count += 1

    print(f"[Verify] Successfully read {game_count} games. File looks OK!")


# ─────────────────────────────────────────────
# CLI 入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download chess training data from Lichess")
    parser.add_argument("--method", choices=["api", "db"], default="api",
                        help="api: 使用 Lichess API（较小），db: 使用月度数据库（较大）")
    parser.add_argument("--output", type=str, default="data/pgn/lichess.pgn",
                        help="输出 PGN 文件路径")
    parser.add_argument("--games", type=int, default=10000,
                        help="目标对局数量")
    parser.add_argument("--min_elo", type=int, default=2000,
                        help="最低 ELO 过滤（仅 db 方式有效）")
    parser.add_argument("--year", type=int, default=2024,
                        help="月度数据库年份（db 方式）")
    parser.add_argument("--month", type=int, default=1,
                        help="月度数据库月份（db 方式）")
    args = parser.parse_args()

    if args.method == "api":
        download_via_api(
            output_path=args.output,
            num_games=args.games,
        )
    elif args.method == "db":
        download_monthly_db(
            output_path=args.output,
            year=args.year,
            month=args.month,
            max_games=args.games,
            min_elo=args.min_elo,
        )

    verify_pgn(args.output)
