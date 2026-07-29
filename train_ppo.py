
import argparse
import math
import os
import shutil

import torch
import torch.nn as nn
from torch.utils.data import BatchSampler, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter

from src.flappy_bird import FlappyBird


def get_args():
    parser = argparse.ArgumentParser(
        """Implementation of PPO to play Flappy Bird""")
    # PPO 常用略高于 DQN 的 Adam lr；环境奖励与 DQN 对齐（+0.1 / +1 / -5）
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    # 与 DQN 对齐：按环境步数计预算（原先按 episode 会严重低估训练量）
    parser.add_argument("--num_iters", type=int, default=2000000,
                        help="Number of environment steps (aligned with DQN)")
    parser.add_argument("--log_path", type=str, default="tensorboard_ppo")
    parser.add_argument("--saved_path", type=str, default="trained_models")
    parser.add_argument("--lmbda", type=float, default=0.95)
    # 单环境短局：少 epoch，避免同批 on-policy 数据过拟合
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--eps", type=float, default=0.2)
    # rollout 不宜过大：早期一局常 <100 步，2048 会把几十局碎轨迹硬拼进一次 GAE
    parser.add_argument("--batch_size", type=int, default=1024,
                        help="Rollout length (steps) before each PPO update")
    parser.add_argument("--mini_batch_size", type=int, default=256)
    parser.add_argument("--max_grad_norm", type=float, default=0.5,
                        help="梯度裁剪，稳定 on-policy 更新")
    parser.add_argument("--entropy_coef", type=float, default=0.02,
                        help="熵系数；FlappyBird 易塌缩成只扇/不扇，略大于默认 0.01")
    parser.add_argument("--vf_coef", type=float, default=0.5,
                        help="Critic 损失系数（与 Actor 共用一步反传时的相对权重）")
    # 对照 DQN 随机探索约 20% 扇翅
    parser.add_argument("--init_flap_prob", type=float, default=0.2,
                        help="初始策略扇翅概率（对齐对照 80% 不扇 / 20% 扇）")
    parser.add_argument("--fps", type=int, default=0,
                        help="游戏帧率；0=不限帧（训练最快），观看效果可设 30；--eval 时默认 30")
    parser.add_argument("--fresh", action="store_true",
                        help="忽略已有模型，从头训练")
    parser.add_argument("--eval", action="store_true",
                        help="推理模式：加载已训模型播放游戏，不训练")
    parser.add_argument("--episodes", type=int, default=10,
                        help="推理模式下播放局数；0 表示一直玩直到手动退出")

    args = parser.parse_args()
    return args


def actor_ckpt_path(saved_path):
    return os.path.join(saved_path, "flappy_bird_actor_good")


def critic_ckpt_path(saved_path):
    return os.path.join(saved_path, "flappy_bird_critic_good")


def try_load_shared_checkpoint(model, optimizer, opt, device):
    """优先加载共享骨干 checkpoint；旧双网络权重与新结构不兼容则从头训练。"""
    shared_path = os.path.join(opt.saved_path, "flappy_bird_ppo")
    if not opt.fresh and os.path.isfile(shared_path):
        try:
            ckpt = torch.load(shared_path, map_location=device)
            model.load_state_dict(ckpt["net"])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", ckpt.get("iter", 0)))
            max_reward = float(ckpt.get("max_reward", 0.0))
            print("Resumed PPO from {} (step={}, max_reward={:.2f})".format(
                shared_path, start_step, max_reward))
            return start_step, max_reward
        except Exception as e:
            print("Failed to resume shared PPO checkpoint ({}), start fresh".format(e))

    actor_path = actor_ckpt_path(opt.saved_path)
    critic_path = critic_ckpt_path(opt.saved_path)
    if not opt.fresh and os.path.isfile(actor_path) and os.path.isfile(critic_path):
        # 可能是新格式兼容文件（shared=True）
        try:
            ckpt = torch.load(actor_path, map_location=device)
            if isinstance(ckpt, dict) and ckpt.get("shared") and "net" in ckpt:
                model.load_state_dict(ckpt["net"])
                if "optimizer" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer"])
                start_step = int(ckpt.get("step", ckpt.get("iter", 0)))
                max_reward = float(ckpt.get("max_reward", 0.0))
                print("Resumed PPO from {} (step={}, max_reward={:.2f})".format(
                    actor_path, start_step, max_reward))
                return start_step, max_reward
        except Exception:
            pass
        print("Found legacy actor/critic checkpoints incompatible with shared ActorCritic; "
              "starting fresh (delete them or pass --fresh to silence).")
    return None


def save_shared_checkpoint(model, optimizer, opt, step, max_reward):
    payload = {
        "net": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "iter": step,
        "max_reward": max_reward,
        "shared": True,
    }
    torch.save(payload, os.path.join(opt.saved_path, "flappy_bird_ppo"))
    torch.save(payload, actor_ckpt_path(opt.saved_path))
    torch.save(payload, critic_ckpt_path(opt.saved_path))


def load_eval_checkpoint(model, saved_path, device):
    """仅加载权重用于推理；优先 shared checkpoint。"""
    candidates = [
        os.path.join(saved_path, "flappy_bird_ppo"),
        actor_ckpt_path(saved_path),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        ckpt = torch.load(path, map_location=device)
        if isinstance(ckpt, dict) and "net" in ckpt:
            model.load_state_dict(ckpt["net"])
        else:
            model.load_state_dict(ckpt)
        step = int(ckpt.get("step", ckpt.get("iter", 0))) if isinstance(ckpt, dict) else 0
        max_reward = float(ckpt.get("max_reward", 0.0)) if isinstance(ckpt, dict) else 0.0
        print("Loaded PPO checkpoint {} (step={}, max_reward={:.2f})".format(
            path, step, max_reward))
        return True
    return False


def evaluate(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic().to(device)
    if not load_eval_checkpoint(model, opt.saved_path, device):
        raise FileNotFoundError(
            "No PPO checkpoint found under {}. Train first or pass --saved_path.".format(
                opt.saved_path))

    model.eval()
    fps = opt.fps if opt.fps > 0 else 30
    FlappyBird.fps = fps
    game_state = FlappyBird("ppo-eval")
    state, _, _ = game_state.step(0)

    episode = 0
    episode_return = 0.0
    episode_len = 0
    print("Eval mode: fps={}, episodes={} (Ctrl+C to quit)".format(
        fps, "inf" if opt.episodes <= 0 else opt.episodes))

    try:
        while opt.episodes <= 0 or episode < opt.episodes:
            with torch.no_grad():
                logits = model.act_logits(state)
                action = int(torch.argmax(logits, dim=1).item())
            state, reward, terminal = game_state.step(action)
            episode_return += reward
            episode_len += 1
            if terminal:
                episode += 1
                print("Episode {}: return={:.2f}, len={}".format(
                    episode, episode_return, episode_len))
                episode_return = 0.0
                episode_len = 0
    except KeyboardInterrupt:
        print("\nEval interrupted.")


class ActorCritic(nn.Module):
    """共享卷积骨干（对齐 DQN 特征提取），再分叉为策略头 / 价值头。"""

    def __init__(self):
        super(ActorCritic, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True))
        self.fc = nn.Sequential(nn.Linear(7 * 7 * 64, 512), nn.ReLU(inplace=True))
        # Actor：将状态特征映射为 2 个动作（不扇翅 / 扇翅）的 logits
        self.policy = nn.Linear(512, 2)
        # Critic：估计当前状态（图片）的期望回报 V(s)
        self.value = nn.Linear(512, 1)

    def encode(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def forward(self, x):
        feat = self.encode(x)
        return self.policy(feat), self.value(feat)

    def act_logits(self, x):
        return self.policy(self.encode(x))

    def values(self, x):
        return self.value(self.encode(x))


def init_flap_prior(model, flap_prob):
    """初始扇翅先验，对齐 DQN 偏置探索（少扇翅）。"""
    last = model.policy
    nn.init.zeros_(last.weight)
    last.bias.data[0] = 0.0
    last.bias.data[1] = math.log(flap_prob / (1.0 - flap_prob))


def compute_advantage(gamma, lmbda, td_delta, dones):
    """GAE；在 done 处断开，避免跨 episode 泄漏。"""
    td_delta = td_delta.detach().cpu().numpy().reshape(-1)
    dones = dones.detach().cpu().numpy().reshape(-1)
    advantage_list = []
    advantage = 0.0
    for delta, done in zip(td_delta[::-1], dones[::-1]):
        advantage = gamma * lmbda * advantage * (1.0 - float(done)) + float(delta)
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(advantage_list, dtype=torch.float)


def ppo_update(opt, model, optimizer, batch, device):
    state_batch, action_batch, reward_batch, next_state_batch, terminal_batch, old_log_prob_batch = zip(*batch)
    states = torch.cat(state_batch, dim=0).to(device)
    actions = torch.tensor(action_batch, device=device)
    rewards = torch.tensor(reward_batch, dtype=torch.float32, device=device).view(-1, 1)
    dones = torch.tensor(terminal_batch, dtype=torch.float32, device=device).view(-1, 1)
    next_states = torch.cat(next_state_batch, dim=0).to(device)
    old_log_probs = torch.tensor(old_log_prob_batch, dtype=torch.float32, device=device)
    rollout_len = len(batch)

    with torch.no_grad():
        # terminal 时 next_state 是重置开局帧（与 DQN 相同），必须用 (1-dones) 屏蔽
        v_s = model.values(states)       # Critic：当前状态价值 V(s)
        v_sp = model.values(next_states) # Critic：下一状态价值 V(s')
        # 单步 TD 目标：r + γ V(s')（终止步 γ 项置 0）
        td_target_step = rewards + opt.gamma * v_sp * (1 - dones)
        # δ_t = r + γV(s') - V(s)：单步 TD 误差。
        # 正 δ 表示「实际回报高于 Critic 预期」，该步动作相对更好；反之更差。
        # 它是 GAE 的基本积木，单独用 δ 当 advantage 方差小但偏差大（只看一步）。
        td_delta = td_target_step - v_s
        # GAE：A_t = Σ (γλ)^k δ_{t+k}，把未来多步 TD 误差折回当前。
        # λ 在偏差与方差间折中：λ→0 近似单步，λ→1 更接近蒙特卡洛整段回报。
        # 动机：FlappyBird 奖励稀疏，单步 δ 信用分配太短；整段回报又噪声大，GAE 是折中。
        advantage = compute_advantage(opt.gamma, opt.lmbda, td_delta, dones).to(device)
        # Critic 回归目标：Ĝ_t = A_t + V(s)。用 GAE 优势「纠正」旧价值，得到更稳的回报估计，
        # 而不是直接用蒙特卡洛回报（方差大）或纯单步 TD 目标（偏差大）。
        td_target = advantage.unsqueeze(1) + v_s
        # 批内标准化 advantage：只改尺度、不改相对排序。
        # 动机：不同 batch / 训练阶段回报量级差很大，标准化后 Actor 梯度幅度更稳，利于 PPO clip。
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

    last_actor_loss = 0.0
    last_critic_loss = 0.0
    last_entropy = 0.0
    for _ in range(opt.epochs):
        for index in BatchSampler(
                SubsetRandomSampler(range(rollout_len)), opt.mini_batch_size, False):
            logits, values = model(states[index])
            dist = torch.distributions.Categorical(logits=logits)
            log_probs = dist.log_prob(actions[index])
            ratio = torch.exp(log_probs - old_log_probs[index])
            adv = advantage[index]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - opt.eps, 1 + opt.eps) * adv
            actor_loss = torch.mean(-torch.min(surr1, surr2))
            critic_loss = nn.functional.mse_loss(values, td_target[index].detach())
            entropy = dist.entropy().mean()
            loss = actor_loss + opt.vf_coef * critic_loss - opt.entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), opt.max_grad_norm)
            optimizer.step()

            last_actor_loss = actor_loss.item()
            last_critic_loss = critic_loss.item()
            last_entropy = entropy.item()

    return last_actor_loss, last_critic_loss, last_entropy


def train(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed(123)
    else:
        torch.manual_seed(123)

    model = ActorCritic().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr, eps=1e-5)

    os.makedirs(opt.saved_path, exist_ok=True)
    resumed = try_load_shared_checkpoint(model, optimizer, opt, device)
    if resumed is None:
        init_flap_prior(model, opt.init_flap_prob)
        step = 0
        max_reward = 0.0
        if os.path.isdir(opt.log_path):
            shutil.rmtree(opt.log_path)
    else:
        step, max_reward = resumed

    os.makedirs(opt.log_path, exist_ok=True)
    writer = SummaryWriter(opt.log_path)
    FlappyBird.fps = opt.fps
    game_state = FlappyBird("ppo")
    state, _, _ = game_state.step(0)

    # 轨迹缓存（rollout buffer），非 DQN 式长期 replay：攒满一批后算 GAE 并更新，随即清空
    replay_memory = []
    episode_return = 0.0
    episode_len = 0
    flap_count = 0
    update_count = 0

    while step < opt.num_iters:
        with torch.no_grad():
            logits = model.act_logits(state)
            # 将策略 logits 转为离散动作分布（不扇翅 / 扇翅）
            action_dist = torch.distributions.Categorical(logits=logits)
            # 按概率采样动作（探索）；评估时用 argmax 见 evaluate()
            action_sample = action_dist.sample()
            # 旧策略 log π(a|s)，供 PPO 重要性采样比率 ratio = π_new / π_old
            old_log_prob = action_dist.log_prob(action_sample).item()
        action = action_sample.item()
        flap_count += int(action == 1)

        next_state, reward, terminal = game_state.step(action)
        # 先存轨迹，满 batch 后再事后用 GAE 估 advantage（信用分配），而非逐步即时更新
        replay_memory.append([state, action, reward, next_state, terminal, old_log_prob])
        state = next_state
        episode_return += reward
        episode_len += 1
        step += 1

        if terminal:
            if episode_return > max_reward:
                max_reward = episode_return
                print("max_reward step: {}/{}, EpisodeReturn: {:.2f}, len: {}".format(
                    step, opt.num_iters, episode_return, episode_len))
            writer.add_scalar("Train/EpisodeReturn", episode_return, step)
            writer.add_scalar("Train/EpisodeLen", episode_len, step)
            episode_return = 0.0
            episode_len = 0

        if len(replay_memory) >= opt.batch_size:
            batch = replay_memory[:opt.batch_size]
            # on-policy：本批用完即弃，避免用过期策略采到的数据继续训
            replay_memory.clear()
            actor_loss, critic_loss, entropy = ppo_update(opt, model, optimizer, batch, device)
            update_count += 1
            flap_rate = flap_count / float(opt.batch_size)
            flap_count = 0
            writer.add_scalar("Train/ActorLoss", actor_loss, step)
            writer.add_scalar("Train/CriticLoss", critic_loss, step)
            writer.add_scalar("Train/Entropy", entropy, step)
            writer.add_scalar("Train/FlapRate", flap_rate, step)
            if update_count % 10 == 0:
                print(
                    "step: {}/{}, updates: {}, actor_loss: {:.4f}, critic_loss: {:.4f}, "
                    "entropy: {:.4f}, flap_rate: {:.3f}, max_reward: {:.2f}".format(
                        step, opt.num_iters, update_count, actor_loss, critic_loss,
                        entropy, flap_rate, max_reward))

        if step % 100000 == 0:
            save_shared_checkpoint(model, optimizer, opt, step, max_reward)

    save_shared_checkpoint(model, optimizer, opt, step, max_reward)


if __name__ == "__main__":
    opt = get_args()
    if opt.eval:
        evaluate(opt)
    else:
        train(opt)
