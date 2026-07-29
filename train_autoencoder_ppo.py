import argparse
import math
import os
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import BatchSampler, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter

from src.flappy_bird import FlappyBird


def get_args():
    parser = argparse.ArgumentParser(
        """Implementation of PPO (CNN-stem + Causal AutoEncoder-ViT) to play Flappy Bird""")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_updates", type=int, default=100,
                        help="前 N 次 PPO update 线性升温到 --lr；0=关闭")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--num_iters", type=int, default=2000000,
                        help="Number of environment steps (aligned with DQN)")
    parser.add_argument("--log_path", type=str, default="tensorboard_ae_vit_ppo")
    parser.add_argument("--saved_path", type=str, default="trained_models")
    parser.add_argument("--lmbda", type=float, default=0.95)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--eps", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=1024,
                        help="Rollout length (steps) before each PPO update")
    parser.add_argument("--mini_batch_size", type=int, default=256)
    parser.add_argument("--max_grad_norm", type=float, default=0.5,
                        help="梯度裁剪，稳定 on-policy 更新")
    parser.add_argument("--entropy_coef", type=float, default=0.02,
                        help="熵系数；FlappyBird 易塌缩成只扇/不扇，略大于默认 0.01")
    parser.add_argument("--vf_coef", type=float, default=0.5,
                        help="Critic 损失系数（与 Actor 共用一步反传时的相对权重）")
    parser.add_argument("--pred_coef", type=float, default=0.05,
                        help="下一图块预测损失 L1 的权重；总损失 = pred_coef*L1 + L2")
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
    parser.add_argument("--no_stem", action="store_true",
                        help="关掉 CNN stem，改为对 84x84 原图直接切 patch")
    parser.add_argument("--img_size", type=int, default=84)
    parser.add_argument("--patch_size", type=int, default=7,
                        help="仅 --no_stem 时生效；84/7=12 → 144 tokens")
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--depth", type=int, default=3,
                        help="Transformer Encoder 层数")
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--mlp_ratio", type=float, default=4.0)
    parser.add_argument("--feat_dim", type=int, default=512,
                        help="CLS 后再投影到该维度，对齐 CNN-PPO 的 512 头")

    args = parser.parse_args()
    return args


def actor_ckpt_path(saved_path):
    return os.path.join(saved_path, "flappy_bird_ae_vit_actor_good")


def critic_ckpt_path(saved_path):
    return os.path.join(saved_path, "flappy_bird_ae_vit_critic_good")


def try_load_shared_checkpoint(model, optimizer, opt, device):
    """优先加载共享骨干 checkpoint；权重不兼容则从头训练。"""
    shared_path = os.path.join(opt.saved_path, "flappy_bird_ae_vit_ppo")
    if not opt.fresh and os.path.isfile(shared_path):
        try:
            ckpt = torch.load(shared_path, map_location=device)
            model.load_state_dict(ckpt["net"])
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", ckpt.get("iter", 0)))
            max_reward = float(ckpt.get("max_reward", 0.0))
            print("Resumed AE-ViT-PPO from {} (step={}, max_reward={:.2f})".format(
                shared_path, start_step, max_reward))
            return start_step, max_reward
        except Exception as e:
            print("Failed to resume AE-ViT-PPO checkpoint ({}), start fresh".format(e))

    actor_path = actor_ckpt_path(opt.saved_path)
    critic_path = critic_ckpt_path(opt.saved_path)
    if not opt.fresh and os.path.isfile(actor_path) and os.path.isfile(critic_path):
        try:
            ckpt = torch.load(actor_path, map_location=device)
            if isinstance(ckpt, dict) and ckpt.get("shared") and "net" in ckpt:
                model.load_state_dict(ckpt["net"])
                if "optimizer" in ckpt:
                    optimizer.load_state_dict(ckpt["optimizer"])
                start_step = int(ckpt.get("step", ckpt.get("iter", 0)))
                max_reward = float(ckpt.get("max_reward", 0.0))
                print("Resumed AE-ViT-PPO from {} (step={}, max_reward={:.2f})".format(
                    actor_path, start_step, max_reward))
                return start_step, max_reward
        except Exception:
            pass
        print("Found incompatible checkpoints; starting fresh "
              "(delete them or pass --fresh to silence).")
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
    torch.save(payload, os.path.join(opt.saved_path, "flappy_bird_ae_vit_ppo"))
    torch.save(payload, actor_ckpt_path(opt.saved_path))
    torch.save(payload, critic_ckpt_path(opt.saved_path))


def load_eval_checkpoint(model, saved_path, device):
    """仅加载权重用于推理；优先 shared checkpoint。"""
    candidates = [
        os.path.join(saved_path, "flappy_bird_ae_vit_ppo"),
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
        print("Loaded AE-ViT-PPO checkpoint {} (step={}, max_reward={:.2f})".format(
            path, step, max_reward))
        return True
    return False


def evaluate(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(opt).to(device)
    if not load_eval_checkpoint(model, opt.saved_path, device):
        raise FileNotFoundError(
            "No AE-ViT-PPO checkpoint found under {}. Train first or pass --saved_path.".format(
                opt.saved_path))

    model.eval()
    fps = opt.fps if opt.fps > 0 else 30
    FlappyBird.fps = fps
    game_state = FlappyBird("ae-vit-ppo-eval")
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


class ConvStem(nn.Module):
    """与 train_ppo CNN 相同的三级卷积，输出 [B, 64, 7, 7] 局部特征图。"""

    def __init__(self, in_chans=4):
        super(ConvStem, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        self.out_chans = 64
        self.grid_size = 7

    def forward(self, x):
        return self.net(x)


class PatchEmbed(nn.Module):
    """将特征图/原图切成不重叠图块，并线性投影到 embed_dim。"""

    def __init__(self, img_size, patch_size, in_chans, embed_dim):
        super(PatchEmbed, self).__init__()
        if img_size % patch_size != 0:
            raise ValueError(
                "img_size ({}) must be divisible by patch_size ({})".format(
                    img_size, patch_size))
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class CausalTransformerBlock(nn.Module):
    """Pre-LN Transformer 层；支持因果 mask（GPT 式只看左侧）。"""

    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.0):
        super(CausalTransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, attn_mask=None):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


def build_causal_mask(seq_len, device):
    """上三角 True = 屏蔽；位置 i 只能 attend 到 j<=i。"""
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)


class ActorCritic(nn.Module):
    """CNN stem + Causal AutoEncoder-ViT → 策略头 / 价值头。

    与标准 ViT-PPO 的关键差异：
    1. token 顺序为 [x_0..x_{N-1}, cls]，CLS 放在末尾，以便因果注意力下仍能看全图；
    2. Transformer 使用因果 mask（类似 GPT）；
    3. 用 y_i 预测下一图块内容 x_{i+1}（辅助损失 L1），迫使表征理解图像；
    4. y_cls → policy/value，PPO 损失 L2 与 train_vit_ppo 一致；
    5. 总损失 L = pred_coef * L1 + L2。

    预测目标取「未加位置编码」的 patch embedding，并 stop-gradient：
    - 位置编码已知，不应成为预测目标；
    - 不对目标反传，避免表征塌缩成常数来「轻松」降低 MSE。
    """

    def __init__(
        self,
        img_size=84,
        patch_size=7,
        in_chans=4,
        embed_dim=256,
        depth=3,
        num_heads=8,
        mlp_ratio=4.0,
        feat_dim=512,
        use_stem=True,
        dropout=0.0,
    ):
        super(ActorCritic, self).__init__()
        self.use_stem = use_stem
        if use_stem:
            self.stem = ConvStem(in_chans)
            self.patch_embed = PatchEmbed(
                img_size=self.stem.grid_size,
                patch_size=1,
                in_chans=self.stem.out_chans,
                embed_dim=embed_dim,
            )
        else:
            self.stem = None
            self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)

        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 位置：前 N 个给图块，最后 1 个给 CLS
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            CausalTransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        # 下一图块预测头：y_i → 预测 x_{i+1}（内容向量）
        self.pred_head = nn.Linear(embed_dim, embed_dim)
        self.fc = nn.Sequential(nn.Linear(embed_dim, feat_dim), nn.ReLU(inplace=True))
        self.policy = nn.Linear(feat_dim, 2)
        self.value = nn.Linear(feat_dim, 1)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _embed_patches(self, x):
        """图像 → patch 内容向量（不含位置编码）。"""
        if self.stem is not None:
            x = self.stem(x)
        return self.patch_embed(x)  # [B, N, D]

    def encode_tokens(self, x):
        """返回 (全部 token 输出 [B,N+1,D], patch 内容 [B,N,D])。"""
        patch_content = self._embed_patches(x)  # [B, N, D]
        cls = self.cls_token.expand(patch_content.size(0), -1, -1)
        # CLS 放末尾：因果 mask 下仍可 attend 到所有图块
        tokens = torch.cat([patch_content, cls], dim=1)  # [B, N+1, D]
        tokens = self.pos_drop(tokens + self.pos_embed)
        attn_mask = build_causal_mask(tokens.size(1), tokens.device)
        for block in self.blocks:
            tokens = block(tokens, attn_mask=attn_mask)
        tokens = self.norm(tokens)
        return tokens, patch_content

    def encode(self, x):
        tokens, _ = self.encode_tokens(x)
        return self.fc(tokens[:, -1])  # y_cls

    def forward(self, x):
        """返回 logits, values, pred_loss(L1)。"""
        tokens, patch_content = self.encode_tokens(x)
        y_patches = tokens[:, :-1]  # [B, N, D]
        y_cls = tokens[:, -1]       # [B, D]

        feat = self.fc(y_cls)
        logits = self.policy(feat)
        values = self.value(feat)

        # L1: y_i 预测 x_{i+1}（i = 0..N-2）；目标 stop-grad
        pred = self.pred_head(y_patches[:, :-1])          # [B, N-1, D]
        target = patch_content[:, 1:].detach()            # [B, N-1, D]
        pred_loss = F.mse_loss(pred, target)

        return logits, values, pred_loss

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


def set_learning_rate(optimizer, base_lr, update_count, warmup_updates):
    """线性 warmup：第 1..warmup_updates 次 update 从 0 → base_lr。"""
    if warmup_updates <= 0:
        lr = base_lr
    else:
        lr = base_lr * min(1.0, float(update_count + 1) / float(warmup_updates))
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    return lr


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
        v_s = model.values(states)
        v_sp = model.values(next_states)
        td_target_step = rewards + opt.gamma * v_sp * (1 - dones)
        td_delta = td_target_step - v_s
        advantage = compute_advantage(opt.gamma, opt.lmbda, td_delta, dones).to(device)
        td_target = advantage.unsqueeze(1) + v_s
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

    last_actor_loss = 0.0
    last_critic_loss = 0.0
    last_entropy = 0.0
    last_pred_loss = 0.0
    for _ in range(opt.epochs):
        for index in BatchSampler(
                SubsetRandomSampler(range(rollout_len)), opt.mini_batch_size, False):
            logits, values, pred_loss = model(states[index])
            dist = torch.distributions.Categorical(logits=logits)
            log_probs = dist.log_prob(actions[index])
            ratio = torch.exp(log_probs - old_log_probs[index])
            adv = advantage[index]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - opt.eps, 1 + opt.eps) * adv
            actor_loss = torch.mean(-torch.min(surr1, surr2))
            critic_loss = F.mse_loss(values, td_target[index].detach())
            entropy = dist.entropy().mean()
            # L2：与 train_vit_ppo 完全一致
            l2 = actor_loss + opt.vf_coef * critic_loss - opt.entropy_coef * entropy
            # L = pred_coef * L1 + L2
            loss = opt.pred_coef * pred_loss + l2

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), opt.max_grad_norm)
            optimizer.step()

            last_actor_loss = actor_loss.item()
            last_critic_loss = critic_loss.item()
            last_entropy = entropy.item()
            last_pred_loss = pred_loss.item()

    return last_actor_loss, last_critic_loss, last_entropy, last_pred_loss


def build_model(opt):
    return ActorCritic(
        img_size=opt.img_size,
        patch_size=opt.patch_size,
        embed_dim=opt.embed_dim,
        depth=opt.depth,
        num_heads=opt.num_heads,
        mlp_ratio=opt.mlp_ratio,
        feat_dim=opt.feat_dim,
        use_stem=not opt.no_stem,
    )


def train(opt):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed(123)
    else:
        torch.manual_seed(123)

    model = build_model(opt).to(device)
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
    game_state = FlappyBird("ae-vit-ppo")
    state, _, _ = game_state.step(0)

    replay_memory = []
    episode_return = 0.0
    episode_len = 0
    flap_count = 0
    update_count = step // max(opt.batch_size, 1)

    num_tokens = model.patch_embed.num_patches
    print(
        "AE-ViT-PPO: stem={}, tokens={}, embed_dim={}, depth={}, heads={}, "
        "feat_dim={}, pred_coef={}, lr={}, warmup_updates={}".format(
            not opt.no_stem, num_tokens, opt.embed_dim, opt.depth, opt.num_heads,
            opt.feat_dim, opt.pred_coef, opt.lr, opt.warmup_updates))

    while step < opt.num_iters:
        with torch.no_grad():
            logits = model.act_logits(state)
            action_dist = torch.distributions.Categorical(logits=logits)
            action_sample = action_dist.sample()
            old_log_prob = action_dist.log_prob(action_sample).item()
        action = action_sample.item()
        flap_count += int(action == 1)

        next_state, reward, terminal = game_state.step(action)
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
            replay_memory.clear()
            lr = set_learning_rate(optimizer, opt.lr, update_count, opt.warmup_updates)
            actor_loss, critic_loss, entropy, pred_loss = ppo_update(
                opt, model, optimizer, batch, device)
            update_count += 1
            flap_rate = flap_count / float(opt.batch_size)
            flap_count = 0
            writer.add_scalar("Train/ActorLoss", actor_loss, step)
            writer.add_scalar("Train/CriticLoss", critic_loss, step)
            writer.add_scalar("Train/Entropy", entropy, step)
            writer.add_scalar("Train/PredLoss", pred_loss, step)
            writer.add_scalar("Train/FlapRate", flap_rate, step)
            writer.add_scalar("Train/LR", lr, step)
            if update_count % 10 == 0:
                print(
                    "step: {}/{}, updates: {}, lr: {:.2e}, actor_loss: {:.4f}, "
                    "critic_loss: {:.4f}, pred_loss: {:.4f}, entropy: {:.4f}, "
                    "flap_rate: {:.3f}, max_reward: {:.2f}".format(
                        step, opt.num_iters, update_count, lr, actor_loss, critic_loss,
                        pred_loss, entropy, flap_rate, max_reward))

        if step % 100000 == 0:
            save_shared_checkpoint(model, optimizer, opt, step, max_reward)

    save_shared_checkpoint(model, optimizer, opt, step, max_reward)


if __name__ == "__main__":
    opt = get_args()
    if opt.eval:
        evaluate(opt)
    else:
        train(opt)
