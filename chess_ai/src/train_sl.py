"""
train_sl.py — 监督学习 (SL) 预训练主程序

用 Lichess 高评级对局数据预训练神经网络，让模型学会基本的象棋走法。

训练目标：
    最小化联合损失：
        L = L_value + L_policy + L2 正则
    其中:
        L_value  = MSE(v_pred, v_target)          价值头损失
        L_policy = CrossEntropy(pi_pred, pi_target)  策略头损失

用法:
    python train_sl.py --config configs/sl_config.yaml
    python train_sl.py --config configs/sl_config.yaml --resume checkpoints/sl/epoch_3.pt
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

# 确保 src/ 目录在导入路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import ChessNet, save_checkpoint, load_checkpoint
from dataset import ChessDataset


# ─────────────────────────────────────────────
# 损失函数与评估指标
# ─────────────────────────────────────────────

@torch.no_grad()
def compute_accuracy(policy_logits: torch.Tensor, policy_target: torch.Tensor, top_k: tuple = (1, 3, 5)) -> dict:
    """
    ── TODO SL-2: 实现 Top-K 准确率计算 ──────────────────────────────────
    分类问题的 Cross-Entropy loss 低并不必然代表预测结果 100% 正确。
    在国际象棋中，我们希望模型往往能在前几的选择中命中专家走法。
    
    请根据网络输出的原始 logits 和真实的 target，计算 Top-K 准确率。
    返回格式：{"top1": float, "top3": float, ...}
    
    引导：
      - 如何用 torch.topk 获取模型预测的 Top K 索引？
      - 怎样把预测的索引范围与正确的目标标签相匹配？
      - 对于一个 batch 的维度如何求平均？
    ──────────────────────────────────────────────────────────────────────
    """
    # YOUR CODE HERE
    raise NotImplementedError("TODO SL-2: 请实现 Top-K 准确率计算")


class EarlyStopping:
    """
    ── TODO SL-3: 实现早停机制 (Early Stopping) ──────────────────────────
    工程实践中，为了防止模型在训练集上过拟合，我们会在验证集 loss 不再降低时
    提前终止训练。
    
    请设计并实现一个能在训练循环中使用的早停类。
    
    引导：
      - 你需要跟踪哪些状态量？（如 best_loss, patience_counter）
      - step 方法的输入和输出该如何设计？
      - 当验证集 loss 在 min_delta 范围内波动时，算不算改善？
    ──────────────────────────────────────────────────────────────────────
    """
    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        # YOUR CODE HERE
        pass

    def step(self, val_loss: float) -> bool:
        # YOUR CODE HERE
        raise NotImplementedError("TODO SL-3: 请实现早停判断逻辑")


def compute_loss(
    policy_logits: torch.Tensor,
    value_pred: torch.Tensor,
    policy_target: torch.Tensor,
    value_target: torch.Tensor,
) -> tuple:
    """
    计算 AlphaZero 联合损失。

    参数:
        policy_logits: (B, NUM_MOVES)  网络 policy head 的原始输出（未 softmax）
        value_pred:    (B, 1)          网络 value head 的输出（已过 tanh）
        policy_target: (B, NUM_MOVES)  目标走法（SL 为 one-hot，RL 为 MCTS 概率）
        value_target:  (B,)            目标局面价值 ∈ {-1, 0, 1}

    返回:
        total_loss:   标量，反向传播用
        loss_policy:  标量，记录用
        loss_value:   标量，记录用

    ── TODO G: 实现损失函数 ───────────────────────────────────────────
    提示：
      1. value_loss:
           将 value_pred squeeze 到 (B,)
           使用 F.mse_loss(value_pred_squeezed, value_target)

      2. policy_loss:
           使用 F.cross_entropy(policy_logits, policy_target)
           注意：F.cross_entropy 接受两种格式：
             - 硬标签：target 为 (B,) long 型类别索引
             - 软标签：target 为 (B, C) 的概率分布（需 PyTorch >= 1.10）
           policy_target 是 one-hot float，可直接用软标签形式

      3. total_loss = policy_loss + value_loss
         （AlphaZero 中不加权，两者等权重）

    返回 (total_loss, policy_loss, value_loss)
    ──────────────────────────────────────────────────────────────────
    """
    # YOUR CODE HERE
    raise NotImplementedError("TODO G: 请实现 compute_loss")


# ─────────────────────────────────────────────
# 单 epoch 训练
# ─────────────────────────────────────────────

def train_one_epoch(
    net: ChessNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    grad_clip: float = 1.0,
) -> dict:
    """
    训练一个 epoch，返回平均损失信息。

    参数:
        net:       模型
        loader:    训练 DataLoader
        optimizer: 优化器
        device:    训练设备
        grad_clip: 梯度裁剪上限

    返回:
        dict: {"loss": float, "loss_policy": float, "loss_value": float}
    """
    net.train()
    total_loss = total_policy = total_value = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc="  Training", leave=False)
    for planes, policy_target, value_target in pbar:
        planes = planes.to(device)
        policy_target = policy_target.to(device)
        value_target = value_target.to(device)

        # 前向传播
        policy_logits, value_pred = net(planes)

        # 计算损失（你来实现 compute_loss）
        loss, loss_p, loss_v = compute_loss(policy_logits, value_pred, policy_target, value_target)

        # ── TODO SL-4: 实现梯度反向传播与优化 ────────────────────────────
        # 此处是深度学习训练的核心。有了联合 loss 之后，请完成网络参数的更新。
        #
        # 引导：
        #   - 在 backward 之前我们要对优化器做什么操作以防止梯度累加？
        #   - 什么是梯度裁剪（Gradient Clipping）？为什么它很重要？如何应用 grad_clip？
        #   - 优化器什么时候 step？
        # ──────────────────────────────────────────────────────────────────
        # YOUR CODE HERE
        raise NotImplementedError("TODO SL-4: 请实现模型反向传播与梯度更新")

        total_loss += loss.item()
        total_policy += loss_p.item()
        total_value += loss_v.item()
        n_batches += 1

        pbar.set_postfix({
            "loss": f"{loss.item():.3f}",
            "p": f"{loss_p.item():.3f}",
            "v": f"{loss_v.item():.3f}",
        })

    return {
        "loss": total_loss / n_batches,
        "loss_policy": total_policy / n_batches,
        "loss_value": total_value / n_batches,
    }


@torch.no_grad()
def evaluate(
    net: ChessNet,
    loader: DataLoader,
    device: str,
) -> dict:
    """在验证集上评估模型，不计算梯度。"""
    net.eval()
    total_loss = total_policy = total_value = 0.0
    n_batches = 0

    for planes, policy_target, value_target in loader:
        planes = planes.to(device)
        policy_target = policy_target.to(device)
        value_target = value_target.to(device)

        policy_logits, value_pred = net(planes)
        loss, loss_p, loss_v = compute_loss(policy_logits, value_pred, policy_target, value_target)

        total_loss += loss.item()
        total_policy += loss_p.item()
        total_value += loss_v.item()
        n_batches += 1

    return {
        "loss": total_loss / n_batches,
        "loss_policy": total_policy / n_batches,
        "loss_value": total_value / n_batches,
    }


# ─────────────────────────────────────────────
# 主训练流程
# ─────────────────────────────────────────────

def main(config_path: str, resume_path: str = None):
    # 加载配置
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = config.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，切换到 CPU")
        device = "cpu"

    torch.manual_seed(config.get("seed", 42))

    # ── 数据加载 ────────────────────────────────
    data_cfg = config["data"]
    pgn_dir = data_cfg["pgn_dir"]
    pgn_files = [f for f in os.listdir(pgn_dir) if f.endswith(".pgn")]
    if not pgn_files:
        raise FileNotFoundError(f"在 {pgn_dir} 中没有找到 .pgn 文件。请先运行 scripts/download_data.py")

    # 加载第一个 PGN 文件（可扩展为多文件）
    pgn_path = os.path.join(pgn_dir, pgn_files[0])
    cache_path = os.path.join(data_cfg["cache_dir"], "sl_cache.npz")

    print(f"[Data] Loading from: {pgn_path}")
    full_dataset = ChessDataset.from_pgn(
        pgn_path,
        max_games=data_cfg.get("max_games", 100000),
        min_elo=data_cfg.get("min_elo", 2000),
        cache_path=cache_path,
    )

    # 划分训练/验证集
    val_ratio = data_cfg.get("val_split", 0.05)
    n_val = int(len(full_dataset) * val_ratio)
    n_train = len(full_dataset) - n_val
    train_set, val_set = random_split(full_dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_set,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
        num_workers=config["training"].get("num_workers", 4),
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config["training"]["batch_size"] * 2,
        shuffle=False,
        num_workers=config["training"].get("num_workers", 4),
        pin_memory=(device == "cuda"),
    )

    print(f"[Data] Train: {n_train} positions, Val: {n_val} positions")

    # ── 模型与优化器 ──────────────────────────
    net = ChessNet(size=config["model"]["size"]).to(device)
    optimizer = torch.optim.Adam(
        net.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )

    # 学习率调度器
    scheduler = None
    if config["training"].get("lr_scheduler") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["training"]["epochs"]
        )

    # 恢复训练
    start_epoch = 0
    ckpt_cfg = config["checkpoint"]
    if resume_path:
        start_epoch = load_checkpoint(net, resume_path, optimizer, device)

    # ── 打印模型信息 ──────────────────────────
    total_params = sum(p.numel() for p in net.parameters())
    print(f"[Model] Size={config['model']['size']}, Params={total_params:,}")
    print(f"[Train] Device={device}, Epochs={config['training']['epochs']}, "
          f"Batch={config['training']['batch_size']}")

    # ── 训练循环 ─────────────────────────────
    best_val_loss = float("inf")

    for epoch in range(start_epoch, config["training"]["epochs"]):
        print(f"\nEpoch {epoch + 1}/{config['training']['epochs']}")

        train_metrics = train_one_epoch(
            net, train_loader, optimizer, device,
            grad_clip=config["training"].get("grad_clip", 1.0)
        )
        val_metrics = evaluate(net, val_loader, device)

        if scheduler:
            scheduler.step()

        # 打印指标
        lr = optimizer.param_groups[0]["lr"]
        print(f"  Train | loss={train_metrics['loss']:.4f}  "
              f"policy={train_metrics['loss_policy']:.4f}  "
              f"value={train_metrics['loss_value']:.4f}")
        print(f"  Val   | loss={val_metrics['loss']:.4f}  "
              f"policy={val_metrics['loss_policy']:.4f}  "
              f"value={val_metrics['loss_value']:.4f}  "
              f"lr={lr:.2e}")

        # 保存检查点
        save_dir = ckpt_cfg["save_dir"]
        if (epoch + 1) % ckpt_cfg.get("save_every", 1) == 0:
            save_checkpoint(net, optimizer, epoch + 1,
                            os.path.join(save_dir, f"epoch_{epoch+1}.pt"))

        # 保存最佳模型
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(net, optimizer, epoch + 1,
                            os.path.join(save_dir, "best.pt"))
            print(f"  ✓ New best val loss: {best_val_loss:.4f}")

    print("\n[Done] SL pre-training complete.")
    print(f"[Done] Best val loss: {best_val_loss:.4f}")
    print(f"[Done] Best checkpoint: {ckpt_cfg['save_dir']}/best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SL Pre-training for Chess AI")
    parser.add_argument("--config", type=str, default="configs/sl_config.yaml")
    parser.add_argument("--resume", type=str, default=None,
                        help="从某个 checkpoint 恢复训练")
    args = parser.parse_args()
    main(args.config, args.resume)
