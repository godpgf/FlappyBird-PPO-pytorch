# FlappyBird PPO / DQN（PyTorch）

用 PPO 或 DQN 训练 AI 玩 Flappy Bird。

算法原理、网络结构与公式说明见：[docs/001-强化学习FlappyBird.md](docs/001-强化学习FlappyBird.md)

## 环境依赖

需安装：`torch`、`pygame`、`numpy`、`tensorboard`（以及 `matplotlib`，环境渲染用）。

在项目根目录执行训练命令。

## 启动训练

### PPO

```bash
python train_ppo.py
```

从头训练（忽略已有 checkpoint）：

```bash
python train_ppo.py --fresh
```

### DQN

```bash
python train_dqn.py
```

从头训练：

```bash
python train_dqn.py --fresh
```

## 推理 / 观看

加载 `trained_models/` 中已保存的模型，用贪心策略播放（默认 30 FPS）。

```bash
# PPO
python train_ppo.py --eval

# DQN
python train_dqn.py --eval

# 指定局数 / 帧率；--episodes 0 表示一直玩
python train_ppo.py --eval --episodes 5 --fps 30
python train_dqn.py --eval --episodes 0 --fps 60
```

按 `Ctrl+C` 可随时退出。

## 参数说明

### `train_ppo.py`

| 参数                  | 默认值               | 说明                                    |
| ------------------- | ----------------- | ------------------------------------- |
| `--lr`              | `2.5e-4`          | 学习率                                   |
| `--gamma`           | `0.99`            | 折扣因子                                  |
| `--lmbda`           | `0.95`            | GAE 的 λ                               |
| `--eps`             | `0.2`             | PPO clip 范围 ε                         |
| `--epochs`          | `4`               | 每次 rollout 更新的 epoch 数                |
| `--batch_size`      | `1024`            | 每次更新前的 rollout 步数                     |
| `--mini_batch_size` | `256`             | 小批量大小                                 |
| `--num_iters`       | `2000000`         | 环境总步数                                 |
| `--max_grad_norm`   | `0.5`             | 梯度裁剪                                  |
| `--entropy_coef`    | `0.02`            | 熵正则系数                                 |
| `--vf_coef`         | `0.5`             | Critic 损失权重                           |
| `--init_flap_prob`  | `0.2`             | 初始策略扇翅概率                              |
| `--log_path`        | `tensorboard_ppo` | TensorBoard 日志目录                      |
| `--saved_path`      | `trained_models`  | 模型保存目录                                |
| `--fps`             | `0`               | 游戏帧率；`0` 不限帧（训练最快）；`--eval` 时未指定则用 30 |
| `--fresh`           | `False`           | 忽略已有模型，从头训练                           |
| `--eval`            | `False`           | 推理模式：加载模型播放，不训练                       |
| `--episodes`        | `10`              | 推理局数；`0` 表示一直玩                        |

示例：

```bash
python train_ppo.py --num_iters 500000 --batch_size 512 --fps 0 --fresh
```

### `train_dqn.py`

| 参数                     | 默认值               | 说明                                    |
| ---------------------- | ----------------- | ------------------------------------- |
| `--image_size`         | `84`              | 输入图像边长                                |
| `--batch_size`         | `32`              | 回放采样 batch 大小                         |
| `--optimizer`          | `rmsprop`         | 优化器：`sgd` / `adam` / `rmsprop`        |
| `--lr`                 | `1e-4`            | 学习率                                   |
| `--gamma`              | `0.99`            | 折扣因子                                  |
| `--initial_epsilon`    | `1.0`             | ε-greedy 初始探索率                        |
| `--final_epsilon`      | `0.1`             | ε-greedy 最终探索率                        |
| `--observation`        | `100`             | 开训前随机填回放的步数                           |
| `--exploration`        | `50000`           | ε 从初始衰减到最终的步数                         |
| `--num_iters`          | `2000000`         | 环境总步数                                 |
| `--replay_memory_size` | `5000`            | 回放缓冲区容量                               |
| `--target_update_freq` | `1000`            | 目标网络硬更新间隔（步）                          |
| `--log_path`           | `tensorboard_dqn` | TensorBoard 日志目录                      |
| `--saved_path`         | `trained_models`  | 模型保存目录                                |
| `--fps`                | `0`               | 游戏帧率；`0` 不限帧（训练最快）；`--eval` 时未指定则用 30 |
| `--fresh`              | `False`           | 忽略已有模型，从头训练                           |
| `--eval`               | `False`           | 推理模式：加载模型播放，不训练                       |
| `--episodes`           | `10`              | 推理局数；`0` 表示一直玩                        |

示例：

```bash
python train_dqn.py --num_iters 500000 --exploration 30000 --fps 0 --fresh
```

## 日志与模型

训练日志可用 TensorBoard 查看：

```bash
tensorboard --logdir tensorboard_ppo
# 或
tensorboard --logdir tensorboard_dqn
```

模型默认保存在 `trained_models/`。未加 `--fresh` 时，若目录中已有 checkpoint 会自动续训。

## 更多的训练方式

```bash
# 将原来ppo中的cnn改成transformer结构
python train_vit_ppo.py
```
