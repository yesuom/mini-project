# Chess AI Mini-Project: AlphaZero-lite

国际象棋 AI，基于 SL（监督学习）+ RL（强化学习）的 AlphaZero 简化版。

---

## 项目结构

```
chess_ai/
├── README.md
├── requirements.txt
├── configs/
│   ├── sl_config.yaml       # SL 超参数
│   └── rl_config.yaml       # RL 超参数
├── src/
│   ├── board.py             # 棋盘编码（TODO: 通道编码逻辑）
│   ├── model.py             # ResNet 双头网络（TODO: ResBlock + Heads）
│   ├── dataset.py           # PGN 解析（TODO: 数据过滤、增强与缓存）
│   ├── mcts.py              # MCTS（TODO: PUCT/反推/模拟/温度采样等）
│   ├── self_play.py         # 自对弈（TODO: 游戏主循环）
│   ├── train_sl.py          # SL 训练（TODO: 优化器、早停与评估指标）
│   ├── train_rl.py          # RL 精炼（TODO: RL步、ELO估算、梯度监控）
│   └── evaluate.py          # 评估（TODO: PGN导出与置信区间）
├── scripts/
│   └── download_data.py     # 数据下载（完整实现）
├── data/pgn/                # 存放 PGN 数据（需手动创建或用脚本下载）
└── checkpoints/             # 训练检查点（自动创建）
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 下载训练数据

```bash
# 方式1：通过 Lichess API 下载 GM 对局（快速，约需几分钟）
python scripts/download_data.py --method api --games 10000 --output data/pgn/lichess.pgn

# 方式2：下载月度数据库（数据更多，需要下载几GB）
python scripts/download_data.py --method db --year 2024 --month 1 --games 50000 --min_elo 2000
```

### 3. SL 预训练

```bash
cd src
python train_sl.py --config ../configs/sl_config.yaml
```

### 4. RL 精炼

```bash
cd src
python train_rl.py --config ../configs/rl_config.yaml
```

### 5. 评估

```bash
# 对比随机走法
cd src
python evaluate.py --model ../checkpoints/sl/best.pt --vs random --games 20

# 对比 Stockfish（需要安装 Stockfish）
python evaluate.py --model ../checkpoints/rl/best.pt --vs stockfish \
    --stockfish_path "C:/path/to/stockfish.exe" --stockfish_level 1
```

---

## TODO 列表（需要你实现的部分）

| 文件 | TODO | 描述 |
|------|------|------|
| `board.py` | TODO 1-5 | 棋盘→17通道 tensor 编码 |
| `model.py` | TODO A-C | 残差块与策略/价值头的实现 |
| `dataset.py` | TODO DS-1 | 样本截断与极端残局数据质量过滤 |
| `dataset.py` | TODO DS-2 | 探索棋盘特征翻转的数据增强方案 |
| `dataset.py` | TODO DS-3 | PGN 语料 Numpy 数据持久化写入与读取机制 |
| `mcts.py` | TODO D-F | PUCT 公式、反向传播逻辑及 MCTS 树木主循环 |
| `mcts.py` | TODO MCTS-1 | 基于探索程度的概率分布非线性温度采样策略 |
| `mcts.py` | TODO MCTS-2 | 从搜索完成的根节点提取动作统计指标与先验概率 |
| `self_play.py` | TODO H | 利用 MCTS 实现强化学习所需的自我对局推演环境 |
| `train_sl.py` | TODO G | AlphaZero 格式的联合损失函数（价值/策略） |
| `train_sl.py` | TODO SL-2 | Top-K 准确率模型评价系统 |
| `train_sl.py` | TODO SL-3 | 防止模型过拟合的早停 (Early Stopping) 判断类 |
| `train_sl.py` | TODO SL-4 | 补充包括防梯度累加与梯度裁剪的核心反向传播 |
| `train_rl.py` | TODO I | 自对弈经验数据中的深度强化学习反向传播修正步 |
| `train_rl.py` | TODO RL-1 | 按 Elo 系统统计模型预估性能增量数学方法 |
| `train_rl.py` | TODO RL-2 | 训练阶段不同接受率与温度阈值的灵敏度分析 |
| `train_rl.py` | TODO RL-3 | (进阶) 自对弈训练环节参数梯度范数监控实现 |
| `evaluate.py` | TODO EVAL-1 | 模拟比赛中对局优胜率指标科学的 Wilson 置信区间 |
| `evaluate.py` | TODO EVAL-2 | 供复盘观测的国际象棋 PGN 解析树建立与导出模块 |

---

## 理论知识指南

> 本节覆盖完成所有 TODO 所需的核心概念，建议**按顺序**阅读后再动手实现。

---

### 一、强化学习基础（RL Fundamentals）

#### 1.1 马尔可夫决策过程（MDP）

象棋可以被精确地建模为一个 MDP，五元组 `(S, A, P, R, γ)`：

| 元素 | 象棋中的含义 |
|------|------------|
| **S**（状态空间） | 所有合法棋盘局面的集合 |
| **A**（动作空间） | 当前局面下所有合法走法（≤ 218 步） |
| **P**（转移概率） | 确定性的（走完一步棋盘状态确定），P(s'\|s,a)=1 |
| **R**（奖励） | 游戏结束时给出：胜利=+1，失败=-1，平局=0；中间步全为 0 |
| **γ**（折扣因子） | 通常设为 1（象棋是有限步数的零和博弈） |

象棋的特点：**稀疏奖励**（只有终局才有回报），这使得纯粹的 Q-learning 等方法难以收敛，MCTS + 神经网络是更合适的方案。

#### 1.2 策略（Policy）与价值函数（Value Function）

- **策略** `π(a|s)`：在状态 `s` 下选择走法 `a` 的概率分布
  - AlphaZero 的目标：学习一个好的策略，使胜率最大化
- **状态价值** `V(s)`：从状态 `s` 出发，按照最优策略 `π*` 行棋时的期望回报
  - 本项目中：`V(s) ∈ (-1, +1)`，网络的 Value Head 学习这个函数
- **动作价值** `Q(s, a)`：在状态 `s` 下执行走法 `a`，之后按最优策略行棋的期望回报
  - MCTS 中的 `Q(s,a) = W(s,a) / N(s,a)`（平均价值）即是对这个函数的估计

#### 1.3 自对弈与 Policy Iteration

AlphaZero 的核心学习框架是**策略迭代**的一种变体：

```
初始策略 π₀（SL预热或随机）
    ↓
自对弈生成数据 → 训练 → 更新策略 π₁
    ↓
自对弈生成数据 → 训练 → 更新策略 π₂
    ↓
    ...（迭代直到收敛）
```

每一轮迭代：策略改进（self-play + MCTS 使走法更强）→ 用新数据更新价值/策略网络 → 更好的策略。

---

### 二、蒙特卡洛树搜索（MCTS）

MCTS 是本项目中**最核心的算法**，每次执行分为四个阶段：

#### 2.1 四个阶段

```
                    根节点 s₀
                   /    |    \
   Selection →  s₁     s₂    s₃
                 |
   Expansion → [叶节点 sₗ]（调用神经网络）
                 |
   Evaluation → value v（神经网络输出）
                 |
   Backprop  → 更新路径上所有节点的 N、W
```

**Selection（选择）**
- 从根节点出发，每次选择 PUCT 值最大的子节点
- 持续向下，直到到达**未展开的叶节点**或**游戏结束节点**

**Expansion（展开）**
- 调用神经网络，获得该叶节点的策略先验 `P(s,a)` 和价值 `v`
- 为该节点所有合法走法创建子节点，初始化 N=0, W=0, prior=P(s,a)

**Backpropagation（反向传播）**
- 从叶节点出发，向根节点回溯
- 每个节点：`N += 1`，`W += v`
- **关键**：每上升一层，价值取反（`v = -v`），因为双方视角交替

#### 2.2 PUCT 公式（核心！）

在 Selection 阶段，选择 UCT 分数最高的子节点：

```
U(s, a) = Q(s, a) + c_puct · P(s, a) · √N(s) / (1 + N(s, a))
            利用项          探索项（置信上界）
```

- `Q(s,a) = W(s,a) / N(s,a)`：已知的平均价值（**利用**）
- `P(s,a)`：神经网络给出的先验概率（好的走法优先探索）
- `√N(s) / (1+N(s,a))`：访问次数少的节点置信上界更高（**探索**）
- `c_puct`：平衡探索/利用的系数（通常 1.0～4.0）

> **直觉**：Q 高说明这步棋经验价值好（利用），P 高说明网络认为这步棋好（先验），N 小说明还没怎么探索过（探索）。三者共同决定下一步探索方向。

#### 2.3 温度参数（Temperature）

MCTS 结束后，根据访问次数 `N(s, a)` 选择走法：

```
π(a|s) ∝ N(s, a)^(1/τ)
```

- `τ = 1`：按访问次数比例采样（训练初期探索）
- `τ → 0`：几乎贪心，选访问次数最多的（评估/推断）
- 本项目中：前 30 步 `τ=1`，之后 `τ=0`

#### 2.4 Dirichlet 噪声

在**根节点**的先验概率中加入噪声，防止搜索每次都走相同路径：

```
P̃(s, a) = (1 - ε) · P(s, a) + ε · η
           其中 η ~ Dirichlet(α)
```

- `α = 0.3`（对象棋），`ε = 0.25`
- 只在**自对弈时**加噪声；评估时不加

---

### 三、神经网络架构（ResNet）

#### 3.1 残差网络（ResNet）

普通深层网络存在**梯度消失**问题。ResBlock 通过跳跃连接解决：

```
x ──────────────────────────────────┐
│                                   │
└─→ Conv → BN → ReLU → Conv → BN ──⊕──→ ReLU → output
                                 （跳跃连接：相加）
```

- 跳跃连接保证了**梯度可以直接反向传播**到早层，缓解梯度消失
- `output = ReLU(F(x) + x)`，其中 `F(x)` 是残差映射
- 网络只需要学习**残差** `F(x) = output - x`，而不是完整映射，更容易优化

#### 3.2 批归一化（Batch Normalization）

在每个卷积层后使用 BN：

```
x_norm = (x - μ_batch) / σ_batch
output = γ · x_norm + β  （γ, β 是可学习参数）
```

- 稳定训练过程，允许更大学习率
- 有轻微正则化效果
- **注意**：训练时用 batch 的均值/方差，推断时用滑动平均的均值/方差

#### 3.3 双头结构（Dual-Head）

网络有两个输出头，**共享主干（ResNet 塔），但任务不同**：

**Policy Head**（策略头）
- 目标：预测在当前局面下，每个走法的概率 `P(s,a)`
- 输出：`(B, 4672)` 的 logits，经 Softmax 后变为概率
- 训练目标：SL 阶段用人类走法 one-hot，RL 阶段用 MCTS 搜索得到的 `π` 分布

**Value Head**（价值头）
- 目标：估计当前方的胜率 `v(s) ∈ (-1, 1)`
- 输出：`(B, 1)` 标量，经 Tanh 归一化
- 训练目标：最终对局结果 `z ∈ {-1, 0, +1}`

#### 3.4 走法编码（Move Encoding）

AlphaZero 将每一步棋编码为一个平面索引：

| 编码类型 | 平面数 | 说明 |
|---------|--------|------|
| 直线/斜线移动（后型） | 8方向 × 7步 = 56 | 车、后、主教、兵、王的走法 |
| 马跳 | 8 | 马的 8 种跳法 |
| 升变（非后） | 3棋子 × 3方向 = 9 | 升变为马/象/车 |
| **合计** | **73 平面 × 64 格 = 4672** | 走法空间大小 |

---

### 四、SL 预训练（Supervised Learning）

#### 4.1 为什么需要 SL 预热？

纯粹从零开始 RL 自对弈（tabula rasa）效果很差，因为：
- 随机初始化的网络走法毫无意义
- MCTS 在一个极差的先验下，搜索效率极低
- 收敛非常慢（AlphaZero 从零开始需要数天 TPU 计算）

SL 预热让模型先学会"走合理的棋"，再用 RL 进一步提升：这是本项目**方案C**的核心思路。

#### 4.2 损失函数

```
L(θ) = L_value + L_policy + L_reg

L_value  = MSE(v, z)              = (z - v)²
L_policy = CrossEntropy(p, π)     = -∑ πᵢ · log(pᵢ)
L_reg    = λ · ||θ||²             (L2 正则，通常 λ = 1e-4)
```

- `v`：网络预测的价值，`z`：真实对局结果
- `p`：网络策略 logits，`π`：目标走法分布（SL 中为 one-hot）
- **价值损失**：让网络学会判断局面好坏
- **策略损失**：让网络学会预测好的走法

---

### 五、RL 精炼（Reinforcement Learning）

#### 5.1 整体迭代框架

```
迭代 k:
  1. 自对弈：用 best_model + MCTS 生成 N 局对局
              每步记录 (s, π_mcts, ?)
  2. 标注：  对局结束后，用结果 z 回填每步的价值目标
  3. 入库：  (s, π_mcts, z) 写入 Replay Buffer
  4. 训练：  从 Buffer 采样 mini-batch，梯度更新 net
  5. 评估：  new_net vs best_net 打 M 局
              如果新模型胜率 > 55%，则 best_net = new_net
```

#### 5.2 Replay Buffer

**为什么需要 Replay Buffer？**
- 消除相邻样本间的时序相关性（防止过拟合到最新对局）
- 数据复用：多个迭代轮次的数据都可参与训练
- 类似 DQN 中的 Experience Replay

**循环替换**：Buffer 满后，最旧的数据被覆盖（FIFO），保证数据的相对新鲜度。

#### 5.3 RL 阶段的训练目标差异

相比 SL 阶段，RL 阶段只有一处不同：**policy target 换成了 MCTS 给出的 π**

```
SL:  policy_target = one_hot(人类实际走的棋步)
RL:  policy_target = MCTS 访问次数归一化后的概率 π(a|s)
```

MCTS 的 `π` 比单步走法更"软"，包含了搜索中对各种走法的综合评估，是比人类走法更好的学习目标。

---

### 六、关键概念速查

| 概念 | 符号 | 含义 |
|------|------|------|
| 状态 | `s` | 棋盘局面（17×8×8 tensor） |
| 动作 | `a` | 一步走法（整数索引 0~4671） |
| 策略先验 | `P(s,a)` | 神经网络对走法的预测概率 |
| 动作价值 | `Q(s,a) = W/N` | MCTS 估计的平均价值 |
| 访问次数 | `N(s,a)` | MCTS 中该走法被探索的次数 |
| MCTS 策略 | `π(a|s)` | 搜索后归一化的访问次数 |
| 价值目标 | `z` | 对局最终结果 ∈ {-1, 0, +1} |
| 价值预测 | `v` | 网络对局面的估值 ∈ (-1, 1) |
| 探索系数 | `c_puct` | PUCT 公式中的平衡超参数 |

---

## 参考文献

- Silver et al. (2017). *Mastering Chess and Shogi by Self-Play with a General Reinforcement Learning Algorithm*. [arXiv:1712.01815](https://arxiv.org/abs/1712.01815)
- Sutton & Barto. *Reinforcement Learning: An Introduction* (2nd Ed.) — Chapter 8 (Monte Carlo), Chapter 13 (Policy Gradient)
- He et al. (2015). *Deep Residual Learning for Image Recognition*. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Lichess Open Database: https://database.lichess.org/
