import argparse
import os
import shutil
from collections import deque
from random import random, sample

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.flappy_bird import FlappyBird


class DeepQNetwork(nn.Module):
    def __init__(self):
        super(DeepQNetwork, self).__init__()

        self.conv1 = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True))

        self.fc1 = nn.Sequential(nn.Linear(7 * 7 * 64, 512), nn.ReLU(inplace=True))
        self.fc2 = nn.Sequential(nn.Linear(512, 2))

    def forward(self, input):
        output = self.conv1(input)
        output = self.conv2(output)
        output = self.conv3(output)
        output = output.view(output.size(0), -1)
        output = self.fc1(output)
        return self.fc2(output)


def get_action_randomly():
    """对照项目：随机探索时 80% 不扇翅，加快收敛。"""
    return 0 if random() < 0.8 else 1


def get_args():
    parser = argparse.ArgumentParser(
        """Implementation of Deep Q Network to play Flappy Bird""")
    parser.add_argument("--image_size", type=int, default=84, help="The common width and height for all images")
    parser.add_argument("--batch_size", type=int, default=32, help="The number of images per batch")
    parser.add_argument("--optimizer", type=str, choices=["sgd", "adam", "rmsprop"], default="rmsprop")
    # 对齐 xmfbit/DQN-FlappyBird：lr=1e-4，ε: 1.0→0.1 / 5e4 步
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--initial_epsilon", type=float, default=1.0)
    parser.add_argument("--final_epsilon", type=float, default=0.1)
    parser.add_argument("--observation", type=int, default=100,
                        help="Random steps to fill replay before training")
    parser.add_argument("--exploration", type=int, default=50000,
                        help="Steps to anneal epsilon from initial to final")
    parser.add_argument("--num_iters", type=int, default=2000000,
                        help="Number of environment steps")
    parser.add_argument("--replay_memory_size", type=int, default=5000,
                        help="Replay buffer capacity")
    parser.add_argument("--target_update_freq", type=int, default=1000,
                        help="Hard update interval for target network")
    parser.add_argument("--log_path", type=str, default="tensorboard_dqn")
    parser.add_argument("--saved_path", type=str, default="trained_models")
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


def dqn_ckpt_path(saved_path):
    return os.path.join(saved_path, "flappy_bird")


def try_load_dqn_checkpoint(model, target_q_net, optimizer, opt, device):
    """若存在 checkpoint 则加载，返回 (iter, epsilon, max_reward)；否则 None。"""
    path = dqn_ckpt_path(opt.saved_path)
    if opt.fresh or not os.path.isfile(path):
        return None

    try:
        ckpt = torch.load(path, map_location=device)

        # 新格式：dict 含 model / target / optimizer / iter / epsilon
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            if "target" in ckpt:
                target_q_net.load_state_dict(ckpt["target"])
            else:
                target_q_net.load_state_dict(model.state_dict())
            if "optimizer" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer"])
                except (ValueError, KeyError):
                    print("Optimizer state mismatch, keep fresh optimizer")
            start_iter = int(ckpt.get("iter", 0))
            epsilon = float(ckpt.get("epsilon", opt.initial_epsilon))
            max_reward = float(ckpt.get("max_reward", 0.0))
        # 旧格式：直接保存的整模 nn.Module
        elif isinstance(ckpt, nn.Module):
            model.load_state_dict(ckpt.state_dict())
            target_q_net.load_state_dict(model.state_dict())
            start_iter, epsilon, max_reward = 0, opt.initial_epsilon, 0.0
        elif isinstance(ckpt, dict):
            # 可能是纯 state_dict
            model.load_state_dict(ckpt)
            target_q_net.load_state_dict(model.state_dict())
            start_iter, epsilon, max_reward = 0, opt.initial_epsilon, 0.0
        else:
            print("Unknown checkpoint format at {}, start fresh".format(path))
            return None
    except Exception as e:
        print("Failed to resume DQN checkpoint ({}), start fresh".format(e))
        return None

    print("Resumed DQN from {} (iter={}, epsilon={:.4f}, max_reward={:.2f})".format(
        path, start_iter, epsilon, max_reward))
    return start_iter, epsilon, max_reward


def save_dqn_checkpoint(model, target_q_net, optimizer, opt, iter, epsilon, max_reward, path=None):
    path = path or dqn_ckpt_path(opt.saved_path)
    torch.save({
        "model": model.state_dict(),
        "target": target_q_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iter": iter,
        "epsilon": epsilon,
        "max_reward": max_reward,
    }, path)


def load_eval_dqn_checkpoint(model, saved_path, device):
    """仅加载权重用于推理。"""
    path = dqn_ckpt_path(saved_path)
    if not os.path.isfile(path):
        return False
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        iter_ = int(ckpt.get("iter", 0))
        max_reward = float(ckpt.get("max_reward", 0.0))
    elif isinstance(ckpt, nn.Module):
        model.load_state_dict(ckpt.state_dict())
        iter_, max_reward = 0, 0.0
    elif isinstance(ckpt, dict):
        model.load_state_dict(ckpt)
        iter_, max_reward = 0, 0.0
    else:
        return False
    print("Loaded DQN checkpoint {} (iter={}, max_reward={:.2f})".format(
        path, iter_, max_reward))
    return True


def evaluate(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepQNetwork().to(device)
    if not load_eval_dqn_checkpoint(model, opt.saved_path, device):
        raise FileNotFoundError(
            "No DQN checkpoint found at {}. Train first or pass --saved_path.".format(
                dqn_ckpt_path(opt.saved_path)))

    model.eval()
    fps = opt.fps if opt.fps > 0 else 30
    FlappyBird.fps = fps
    game_state = FlappyBird("dqn-eval")
    state, _, _ = game_state.step(0)

    episode = 0
    episode_return = 0.0
    episode_len = 0
    print("Eval mode: fps={}, episodes={} (Ctrl+C to quit)".format(
        fps, "inf" if opt.episodes <= 0 else opt.episodes))

    try:
        while opt.episodes <= 0 or episode < opt.episodes:
            with torch.no_grad():
                action = int(model(state).argmax().item())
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


def train(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed(123)
    else:
        torch.manual_seed(123)

    model = DeepQNetwork().to(device)
    target_q_net = DeepQNetwork().to(device)
    target_q_net.load_state_dict(model.state_dict())

    os.makedirs(opt.saved_path, exist_ok=True)
    if opt.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=opt.lr)
    elif opt.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=opt.lr)
    criterion = nn.MSELoss()

    resumed = try_load_dqn_checkpoint(model, target_q_net, optimizer, opt, device)
    if resumed is None:
        iter = 0
        epsilon = opt.initial_epsilon
        max_reward = 0.0
        if os.path.isdir(opt.log_path):
            shutil.rmtree(opt.log_path)
    else:
        iter, epsilon, max_reward = resumed

    os.makedirs(opt.log_path, exist_ok=True)
    writer = SummaryWriter(opt.log_path)

    # fps<=0 不限帧加快训练；>0 按指定帧率渲染便于观察
    FlappyBird.fps = opt.fps
    game_state = FlappyBird("dqn")
    state, _, _ = game_state.step(0)

    replay_memory = deque(maxlen=opt.replay_memory_size)
    epsilon_delta = (opt.initial_epsilon - opt.final_epsilon) / max(opt.exploration, 1)

    # 先随机填充 replay，再开始训练（对照 observation）
    for _ in range(opt.observation):
        action = get_action_randomly()
        next_state, reward, terminal = game_state.step(action)
        replay_memory.append((state, action, reward, next_state, terminal))
        state = next_state

    episode_return = 0.0
    loss = 0.0
    while iter < opt.num_iters:
        prediction = model(state)
        if random() <= epsilon:
            action = get_action_randomly()
        else:
            action = prediction.argmax().item()

        next_state, reward, terminal = game_state.step(action)
        replay_memory.append((state, action, reward, next_state, terminal))
        state = next_state
        episode_return += reward

        if terminal:
            if episode_return > max_reward:
                max_reward = episode_return
                print("max_reward Iteration: {}/{}, Action: {}, Loss: {}, Epsilon {:.4f}, EpisodeReturn: {}, Q-value: {}".format(
                    iter + 1,
                    opt.num_iters,
                    action,
                    loss if isinstance(loss, float) else loss.item(),
                    epsilon, episode_return, torch.max(prediction).item()))
            episode_return = 0.0

        batch = sample(replay_memory, min(len(replay_memory), opt.batch_size))
        state_batch, action_batch, reward_batch, next_state_batch, terminal_batch = zip(*batch)
        states = torch.cat(state_batch, dim=0).to(device)
        actions = torch.tensor(action_batch, device=device).view(-1, 1)
        rewards = torch.tensor(reward_batch, dtype=torch.float32, device=device).view(-1, 1)
        dones = torch.tensor(terminal_batch, dtype=torch.float32, device=device).view(-1, 1)
        next_states = torch.cat(next_state_batch, dim=0).to(device)

        q_values = model(states).gather(1, actions)
        with torch.no_grad():
            max_next_q_values = target_q_net(next_states).max(1)[0].view(-1, 1)
            q_targets = rewards + opt.gamma * max_next_q_values * (1 - dones)
        optimizer.zero_grad()
        loss = criterion(q_values, q_targets)
        loss.backward()
        optimizer.step()

        if epsilon > opt.final_epsilon:
            epsilon = max(opt.final_epsilon, epsilon - epsilon_delta)

        if iter % opt.target_update_freq == 0:
            target_q_net.load_state_dict(model.state_dict())

        if iter % 1000 == 0:
            print("Iteration: {}/{}, Action: {}, Loss: {}, Epsilon {:.4f}, Reward: {}, Q-value: {}".format(
                iter + 1,
                opt.num_iters,
                action,
                loss.item(),
                epsilon, reward, torch.max(prediction).item()))
        iter += 1
        writer.add_scalar('Train/Loss', loss.item(), iter)
        writer.add_scalar('Train/Epsilon', epsilon, iter)
        writer.add_scalar('Train/Reward', reward, iter)
        writer.add_scalar('Train/Q-value', torch.max(prediction).item(), iter)
        # 定期写最新 checkpoint，中断后可自动续训
        if iter % 10000 == 0:
            save_dqn_checkpoint(model, target_q_net, optimizer, opt, iter, epsilon, max_reward)
        if iter % 1000000 == 0:
            save_dqn_checkpoint(
                model, target_q_net, optimizer, opt, iter, epsilon, max_reward,
                path="{}/flappy_bird_{}".format(opt.saved_path, iter))
    save_dqn_checkpoint(model, target_q_net, optimizer, opt, iter, epsilon, max_reward)


if __name__ == "__main__":
    opt = get_args()
    if opt.eval:
        evaluate(opt)
    else:
        train(opt)
