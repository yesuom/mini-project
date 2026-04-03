"""
train_rl.py — 强化学习 (RL) 精炼主程序

基于 SL 预训练的模型，通过迭代自对弈 + 训练的方式持续改进。

每轮 RL 迭代流程:
    1. 自对弈：用当前最优模型生成 N 局对局数据
    2. 存入 Replay Buffer
    3. 从 Buffer 中采样训练若干步
    4. 评估：新模型 vs 旧模型，胜率 > threshold 则更新

用法:
    python train_rl.py --config configs/rl_config.yaml
"""

import os
import sys
import copy
import argparse
import yaml
import numpy as np
import torch
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import ChessNet, save_checkpoint, load_checkpoint
from mcts import MCTS
from self_play import generate_self_play_data, ReplayBuffer
from train_sl import compute_loss  # 复用 SL 的损失函数


# ─────────────────────────────────────────────
# 模型评估对弈（完整提供）
# ─────────────────────────────────────────────

def estimate_elo_gain(win_rate: float, base_elo_diff: int = 0) -> float:
    """
    ── TODO RL-1: 根据胜率估算 ELO 增量 ──────────────────────────────────
    在评估中，新模型如果取得一定胜率，意味着其 ELO 强于旧模型。
    
    请根据给定的胜率 win_rate，推算新模型比旧模型强了多少 ELO 分。
    
    引导：
      - 查阅 ELO 评级系统的预期胜率公式：E = 1 / (1 + 10^(-ΔElo/400))
      - 利用上述公式反推 ΔElo 的解析表达式。
    ──────────────────────────────────────────────────────────────────────
    """
    # YOUR CODE HERE
    raise NotImplementedError("TODO RL-1: 请实现 ELO 增量估算")


def play_match(
    net_new: ChessNet,
    net_old: ChessNet,
    mcts_config: dict,
    num_games: int,
    device: str,
) -> float:
    """
    让新旧两个模型对弈，返回新模型的胜率。

    参数:
        net_new:     候选新模型
        net_old:     当前最优模型
        mcts_config: MCTS 配置
        num_games:   评估局数
        device:      计算设备

    返回:
        new_win_rate: float ∈ [0, 1]，新模型的胜率（平局算0.5分）
    """
    mcts_new = MCTS(net_new, mcts_config)
    mcts_old = MCTS(net_old, mcts_config)

    new_score = 0.0
    half = num_games // 2  # 各执白/黑一半

    for game_idx in range(num_games):
        board = chess.Board()
        # 前半局：新模型执白，后半局：新模型执黑
        new_plays_white = (game_idx < half)

        step = 0
        max_steps = 512
        while not board.is_game_over() and step < max_steps:
            # 判断当前是哪个模型的回合
            if (board.turn == chess.WHITE) == new_plays_white:
                mcts_current = mcts_new
            else:
                mcts_current = mcts_old

            # 评估时温度=0（贪心）
            move = mcts_current.select_move(board, temperature=0)
            board.push(move)
            step += 1

        # 计算结果
        result = board.result()  # "1-0", "0-1", "1/2-1/2"
        if result == "1-0":
            new_score += 1.0 if new_plays_white else 0.0
        elif result == "0-1":
            new_score += 0.0 if new_plays_white else 1.0
        else:
            new_score += 0.5  # 平局

    win_rate = new_score / num_games
    return win_rate


# ─────────────────────────────────────────────
# 单次 RL 训练步
# ─────────────────────────────────────────────

def rl_train_step(
    net: ChessNet,
    buffer: ReplayBuffer,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    device: str,
    grad_clip: float = 1.0,
) -> dict:
    """
    从 Replay Buffer 采样一个 batch，执行一次梯度更新。

    ── TODO I: 实现 RL 训练步 ────────────────────────────────────────────
    提示：
      1. 从 buffer.sample(batch_size) 获取 (planes, policies, values)
      2. 转换为 torch tensor，移到 device
      3. 调用 net(planes) 获取 (policy_logits, value_pred)
      4. 调用 compute_loss 计算损失
      5. 反向传播与优化（不要忘记梯度裁剪！）

    ── TODO RL-3 (进阶): 梯度范数监控 ────────────────────────────────────
    在 RL 训练中，数据分布是不断变化的，很容易遇到梯度爆炸或消失问题。
    请补充计算并记录当前网络所有参数的 L2 梯度范数，将其添加到返回的字典中。
    
    引导：
      - 遍历 net.parameters()，如果 p.grad 不为 None，累加其平方和后再开方。
    ──────────────────────────────────────────────────────────────────────
    """
    net.train()
    # YOUR CODE HERE
    raise NotImplementedError("TODO I: 请实现 rl_train_step")


# ─────────────────────────────────────────────
# RL 主迭代循环
# ─────────────────────────────────────────────

def main(config_path: str):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = config.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，切换到 CPU")
        device = "cpu"

    torch.manual_seed(config.get("seed", 42))

    # ── 加载 SL 预训练模型 ────────────────────
    net = ChessNet(size=config["model"]["size"]).to(device)
    sl_ckpt = config["model"].get("sl_checkpoint")
    if sl_ckpt and os.path.exists(sl_ckpt):
        load_checkpoint(net, sl_ckpt, device=device)
        print(f"[RL] Loaded SL checkpoint: {sl_ckpt}")
    else:
        print("[RL] Warning: No SL checkpoint found, starting from random weights!")

    # 保存"当前最优"模型副本
    best_net = copy.deepcopy(net)

    # ── Replay Buffer ─────────────────────────
    buf_cfg = config["replay_buffer"]
    buffer = ReplayBuffer(max_size=buf_cfg["max_size"])

    # 尝试从磁盘恢复 Buffer
    buf_save_path = os.path.join(config["checkpoint"]["save_dir"], "replay_buffer.npz")
    if os.path.exists(buf_save_path):
        buffer.load(buf_save_path)

    # ── 优化器 ────────────────────────────────
    train_cfg = config["training"]
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    mcts_config = config["mcts"]
    eval_cfg = config["evaluation"]
    rl_cfg = config["rl"]
    save_dir = config["checkpoint"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # ── RL 主循环 ─────────────────────────────
    print(f"\n[RL] Starting RL refinement for {rl_cfg['num_iterations']} iterations")

    for iteration in range(1, rl_cfg["num_iterations"] + 1):
        print(f"\n{'='*60}")
        print(f"[RL] Iteration {iteration}/{rl_cfg['num_iterations']}")

        # 步骤 1: 自对弈生成数据
        print("[RL] Step 1: Self-play...")
        mcts = MCTS(best_net, mcts_config)
        new_samples = generate_self_play_data(
            mcts, config, num_games=config["self_play"]["games_per_iter"]
        )

        # 步骤 2: 存入 Replay Buffer
        buffer.push(new_samples)
        print(f"[RL] Buffer size: {len(buffer)} / {buffer.max_size}")

        # 步骤 3: 检查 Buffer 是否足够
        if len(buffer) < buf_cfg["min_size"]:
            print(f"[RL] Buffer too small ({len(buffer)} < {buf_cfg['min_size']}), skipping training")
            continue

        # 步骤 4: 训练
        print(f"[RL] Step 2: Training ({train_cfg['train_steps_per_iter']} steps)...")
        loss_history = []
        for step in range(train_cfg["train_steps_per_iter"]):
            metrics = rl_train_step(
                net, buffer, optimizer,
                batch_size=train_cfg["batch_size"],
                device=device,
                grad_clip=train_cfg.get("grad_clip", 1.0),
            )
            loss_history.append(metrics["loss"])

            if (step + 1) % 100 == 0:
                avg_loss = np.mean(loss_history[-100:])
                print(f"  Step {step+1}/{train_cfg['train_steps_per_iter']}: "
                      f"avg_loss={avg_loss:.4f}")

        # 步骤 5: 评估 - 新模型 vs 旧模型
        print(f"[RL] Step 3: Evaluating ({eval_cfg['eval_games']} games)...")
        win_rate = play_match(
            net_new=net,
            net_old=best_net,
            mcts_config=mcts_config,
            num_games=eval_cfg["eval_games"],
            device=device,
        )
        print(f"[RL] New model win rate: {win_rate:.3f} "
              f"(threshold: {eval_cfg['update_threshold']})")

        # 步骤 6: 若新模型更好，更新最优模型
        # ── TODO RL-2: 模型更新策略的超参数敏感性分析 ─────────────────────
        # 当前 update_threshold 直接从 config 获取（通常大于 0.5）。
        # 请思考并尝试：如果你把该阈值设为 0.5 会怎样？如果设为 0.6 又会怎样？
        # 较高的阈值是否总是更好？为什么？
        # ──────────────────────────────────────────────────────────────────
        if win_rate >= eval_cfg["update_threshold"]:
            best_net = copy.deepcopy(net)
            print(f"[RL] ✓ Model updated! Win rate: {win_rate:.3f}")
        else:
            # 恢复到最优模型（丢弃本轮更新）
            net.load_state_dict(best_net.state_dict())
            print(f"[RL] ✗ Model NOT updated. Reverted to best.")

        # 保存检查点
        save_checkpoint(best_net, optimizer, iteration,
                        os.path.join(save_dir, f"iter_{iteration}.pt"))
        save_checkpoint(best_net, optimizer, iteration,
                        os.path.join(save_dir, "best.pt"))
        buffer.save(buf_save_path)

    print(f"\n[Done] RL training complete. Best model: {save_dir}/best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RL Refinement for Chess AI")
    parser.add_argument("--config", type=str, default="configs/rl_config.yaml")
    args = parser.parse_args()
    main(args.config)
