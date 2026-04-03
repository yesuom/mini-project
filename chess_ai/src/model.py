"""
model.py — 神经网络模型定义

实现 AlphaZero 风格的双头残差网络（ResNet + Policy Head + Value Head）。

网络结构概览:
  Input: (B, 17, 8, 8)
    │
    ├── ConvBlock: Conv(17→C, 3×3) + BN + ReLU
    │
    ├── [ResBlock] × N  (N 和 C 由 `size` 配置决定)
    │
    ├── Policy Head → (B, NUM_MOVES)
    │     Conv(C→2, 1×1) + BN + ReLU → Flatten → Linear → Softmax
    │
    └── Value Head  → (B, 1)
          Conv(C→1, 1×1) + BN + ReLU → Flatten → Linear → ReLU
          → Linear(→1) → Tanh

模型规格:
  - small:  N=6,  C=128  (适合 CPU 实验)
  - medium: N=10, C=256  (RTX 3050 推荐)
  - large:  N=20, C=256  (接近 AlphaZero 规模)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from board import NUM_MOVES, NUM_CHANNELS

# ─────────────────────────────────────────────
# 模型规格字典
# ─────────────────────────────────────────────

MODEL_CONFIGS = {
    "small":  {"num_blocks": 6,  "num_channels": 128},
    "medium": {"num_blocks": 10, "num_channels": 256},
    "large":  {"num_blocks": 20, "num_channels": 256},
}


# ─────────────────────────────────────────────
# 构建模块
# ─────────────────────────────────────────────

class ConvBlock(nn.Module):
    """
    初始卷积块：Conv → BatchNorm → ReLU

    将输入 (B, in_channels, 8, 8) 转化为 (B, out_channels, 8, 8)。
    使用 padding=1 保持空间尺寸不变。
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """
    残差块：两层 Conv+BN，带跳跃连接。

    结构：
      x → Conv(C→C, 3×3) + BN + ReLU
        → Conv(C→C, 3×3) + BN
        → + x（跳跃连接）
        → ReLU

    参数:
        num_channels: 输入和输出通道数（相同，保持维度）

    ── TODO A: 实现 ResBlock ──────────────────────────────────────────────
    提示：
      1. __init__ 中定义两个 Conv2d（kernel_size=3, padding=1, bias=False）
         和两个 BatchNorm2d
      2. forward 中实现两层卷积，最后 out = F.relu(residual + x)
    ──────────────────────────────────────────────────────────────────────
    """
    def __init__(self, num_channels: int):
        super().__init__()
        # YOUR CODE HERE
        raise NotImplementedError("TODO A: 请实现 ResBlock.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # YOUR CODE HERE
        raise NotImplementedError("TODO A: 请实现 ResBlock.forward")


class PolicyHead(nn.Module):
    """
    策略头：将特征图转化为走法概率分布。

    结构：
      (B, C, 8, 8)
        → Conv(C→2, 1×1) + BN + ReLU
        → Flatten → (B, 128)
        → Linear(128 → NUM_MOVES)
      输出 logits (B, NUM_MOVES)，调用方需自行 Softmax 或用 CrossEntropy Loss。

    ── TODO B: 实现 PolicyHead ───────────────────────────────────────────
    提示：
      - 1×1 卷积将通道数压缩到 2（类似 AlphaZero）
      - Flatten 之前 shape 为 (B, 2, 8, 8) → Flatten 后为 (B, 128)
      - 注意：输出的是 raw logits，不要在这里做 softmax
    ──────────────────────────────────────────────────────────────────────
    """
    def __init__(self, num_channels: int):
        super().__init__()
        # YOUR CODE HERE
        raise NotImplementedError("TODO B: 请实现 PolicyHead.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # YOUR CODE HERE
        raise NotImplementedError("TODO B: 请实现 PolicyHead.forward")


class ValueHead(nn.Module):
    """
    价值头：将特征图转化为局面评估标量。

    结构：
      (B, C, 8, 8)
        → Conv(C→1, 1×1) + BN + ReLU
        → Flatten → (B, 64)
        → Linear(64 → 256) + ReLU
        → Linear(256 → 1)
        → Tanh
      输出 (B, 1)，范围 (-1, 1)。

    ── TODO C: 实现 ValueHead ────────────────────────────────────────────
    提示：
      - 1×1 卷积将通道数压缩到 1
      - 两层全连接，最终用 Tanh 归一化到 (-1, 1)
      - 输出形状应该是 (B, 1)
    ──────────────────────────────────────────────────────────────────────
    """
    def __init__(self, num_channels: int):
        super().__init__()
        # YOUR CODE HERE
        raise NotImplementedError("TODO C: 请实现 ValueHead.__init__")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # YOUR CODE HERE
        raise NotImplementedError("TODO C: 请实现 ValueHead.forward")


# ─────────────────────────────────────────────
# 完整网络
# ─────────────────────────────────────────────

class ChessNet(nn.Module):
    """
    AlphaZero 风格双头残差网络。

    使用方法:
        net = ChessNet(size="medium")
        policy_logits, value = net(x)  # x: (B, 17, 8, 8)

    参数:
        size: 模型规格，"small" / "medium" / "large"
    """

    def __init__(self, size: str = "medium"):
        super().__init__()
        cfg = MODEL_CONFIGS[size]
        C = cfg["num_channels"]
        N = cfg["num_blocks"]

        # 初始卷积块（完整提供）
        self.conv_block = ConvBlock(NUM_CHANNELS, C)

        # 残差塔（完整提供组装，但 ResBlock 需要你实现）
        self.res_tower = nn.Sequential(*[ResBlock(C) for _ in range(N)])

        # 双头（需要你实现）
        self.policy_head = PolicyHead(C)
        self.value_head = ValueHead(C)

        # 参数初始化（完整提供）
        self._init_weights()

    def _init_weights(self):
        """He 初始化，适合 ReLU 激活的网络。"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        """
        前向传播。

        参数:
            x: (B, 17, 8, 8) 棋盘状态 tensor

        返回:
            policy_logits: (B, NUM_MOVES) 走法 logits（未经过 Softmax）
            value: (B, 1) 局面评估，范围 (-1, 1)
        """
        x = self.conv_block(x)
        x = self.res_tower(x)
        policy_logits = self.policy_head(x)
        value = self.value_head(x)
        return policy_logits, value

    @torch.no_grad()
    def predict(self, planes: "np.ndarray", device: str = "cuda") -> tuple:
        """
        单局面推理（不计算梯度）。

        参数:
            planes: (17, 8, 8) numpy 数组，board_to_planes 的输出
            device: 推理设备

        返回:
            policy: (NUM_MOVES,) numpy 数组，Softmax 后的概率
            value:  float，局面估值 ∈ (-1, 1)
        """
        import numpy as np
        self.eval()
        x = torch.from_numpy(planes).unsqueeze(0).to(device)  # (1, 17, 8, 8)
        logits, v = self(x)
        policy = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        value = v.squeeze().item()
        return policy, value


# ─────────────────────────────────────────────
# 检查点工具（完整提供）
# ─────────────────────────────────────────────

def save_checkpoint(net: ChessNet, optimizer, epoch: int, path: str):
    """保存训练检查点。"""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, path)
    print(f"[Checkpoint] Saved to {path}")


def load_checkpoint(net: ChessNet, path: str, optimizer=None, device: str = "cuda"):
    """加载检查点（训练恢复或评估）。"""
    checkpoint = torch.load(path, map_location=device)
    net.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint.get("epoch", 0)
    print(f"[Checkpoint] Loaded from {path} (epoch {epoch})")
    return epoch


# ─────────────────────────────────────────────
# 快速验证
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    net = ChessNet(size="medium").to(device)
    total_params = sum(p.numel() for p in net.parameters())
    print(f"Total parameters: {total_params:,}")

    # 随机输入测试
    dummy = torch.randn(4, NUM_CHANNELS, 8, 8).to(device)
    policy, value = net(dummy)
    print(f"Policy shape: {policy.shape}")  # 期望: (4, 4672)
    print(f"Value shape:  {value.shape}")   # 期望: (4, 1)
    print(f"Policy softmax sum: {torch.softmax(policy, dim=-1).sum(dim=-1)}")  # 应全为 1.0
    print(f"Value range: [{value.min():.3f}, {value.max():.3f}]")  # 应在 (-1, 1)
