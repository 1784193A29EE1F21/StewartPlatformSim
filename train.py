# train.py
import argparse
import gc
import os
import random
import shutil
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from env_motrix import StewartEnv


class Policy(nn.Module):
    def __init__(self, obs_dim, act_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, act_dim),
        )
        self._init_weights()
        # Use scheduled fixed exploration std for more stable PPO updates.
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2), requires_grad=False)

    def forward(self, x):
        mu = self.net(x)
        std = torch.exp(self.log_std)
        return mu, std

    def _init_weights(self):
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.constant_(module.bias, 0.0)
        last = self.net[-1]
        if isinstance(last, nn.Linear):
            nn.init.orthogonal_(last.weight, gain=0.01)


class ValueNet(nn.Module):
    def __init__(self, obs_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self._init_weights()

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def _init_weights(self):
        for module in self.net:
            if isinstance(module, nn.Linear):
                gain = 1.0 if module is self.net[-1] else np.sqrt(2.0)
                nn.init.orthogonal_(module.weight, gain=gain)
                nn.init.constant_(module.bias, 0.0)


class RunningMeanStd:
    def __init__(self, shape, epsilon=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / total_count
        new_var = m2 / total_count

        self.mean = new_mean
        self.var = np.maximum(new_var, 1e-12)
        self.count = total_count

    def normalize(self, x, clip=10.0):
        x = np.asarray(x, dtype=np.float32)
        norm = (x - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        if clip is not None and clip > 0:
            norm = np.clip(norm, -clip, clip)
        return norm.astype(np.float32)


def save_policy_with_obs_norm(path, policy, obs_rms, obs_norm_clip):
    # Keep .pt format backward-compatible (state_dict only), and save
    # observation normalization stats in a sidecar npz file.
    torch.save(policy.state_dict(), path)
    np.savez(
        f"{path}.obsnorm.npz",
        mean=obs_rms.mean.astype(np.float32),
        var=obs_rms.var.astype(np.float32),
        count=np.array([obs_rms.count], dtype=np.float64),
        clip=np.array([obs_norm_clip], dtype=np.float32),
    )


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_gae(rewards, values, dones, last_value, gamma, lam):
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)

    if rewards.ndim == 1:
        adv = np.zeros_like(rewards, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            v_next = last_value if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + gamma * v_next * mask - values[t]
            gae = delta + gamma * lam * mask * gae
            adv[t] = gae
        returns = adv + values
        return adv, returns

    # Vectorized environments: rewards/values/dones shape (T, N)
    t_steps, n_envs = rewards.shape
    adv = np.zeros((t_steps, n_envs), dtype=np.float32)
    gae = np.zeros((n_envs,), dtype=np.float32)
    last_value = np.asarray(last_value, dtype=np.float32).reshape(n_envs)
    for t in reversed(range(t_steps)):
        mask = 1.0 - dones[t]
        v_next = last_value if t == t_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * v_next * mask - values[t]
        gae = delta + gamma * lam * mask * gae
        adv[t] = gae
    returns = adv + values
    return adv, returns


def sync_env_params(src_env, dst_env):
    keys = [
        "init_tilt_deg",
        "min_init_tilt_deg",
        "init_ball_radius_ratio",
        "still_xy",
        "still_center_xy",
        "still_vel",
        "still_xy_hysteresis",
        "still_vel_hysteresis",
        "zero_vel_thresh",
        "still_top_ang_vel",
        "slow_vel",
        "still_steps_needed",
        "fall_penalty",
        "max_episode_steps",
        "timeout_penalty",
        "vel_smooth",
        "action_smooth",
        "k_center",
        "k_progress",
        "k_action",
        "k_action_delta",
        "k_vel",
        "k_tilt",
        "k_time",
        "k_still",
        "k_still_center",
        "k_slow",
        "k_center_bonus",
        "k_unstable",
        "k_top_ang",
        "progress_clip",
        "center_control_radius",
        "center_control_min_gain",
    ]
    for key in keys:
        setattr(dst_env, key, getattr(src_env, key))


class VecStewartEnv:
    def __init__(self, model_path, num_envs):
        self.envs = [StewartEnv(model_path) for _ in range(num_envs)]
        self.num_envs = len(self.envs)

    def reset(self):
        return np.stack([env.reset() for env in self.envs], axis=0)

    def reset_at(self, idx):
        return self.envs[idx].reset()

    def step(self, actions):
        obs_list = []
        rew_list = []
        done_list = []
        info_list = []
        for env, act in zip(self.envs, actions):
            obs, rew, done, info = env.step(act)
            obs_list.append(obs)
            rew_list.append(float(rew))
            done_list.append(bool(done))
            info_list.append(info)
        return (
            np.stack(obs_list, axis=0),
            np.asarray(rew_list, dtype=np.float32),
            np.asarray(done_list, dtype=np.float32),
            info_list,
        )


def apply_staged_curriculum(env, epoch, curriculum_epochs):
    # Start increasing difficulty earlier (~200 epochs by default setting).
    stage1_end = min(100, max(1, curriculum_epochs))
    stage2_end = min(700, max(1, curriculum_epochs))

    if epoch < stage1_end:
        env.min_init_tilt_deg = 0.5
        env.init_tilt_deg = 3.0
        env.init_ball_radius_ratio = 0.06
    elif epoch < stage2_end:
        env.min_init_tilt_deg = 1.0
        env.init_tilt_deg = 5.5
        env.init_ball_radius_ratio = 0.15
    else:
        env.min_init_tilt_deg = 1.8
        env.init_tilt_deg = 7.0
        env.init_ball_radius_ratio = 0.22


def evaluate_policy(policy, env, device, obs_rms, obs_norm_clip, episodes, max_steps, seed_base):
    rng_state = np.random.get_state()
    was_training = policy.training
    policy.eval()

    returns = []
    lengths = []
    successes = 0
    for ep in range(episodes):
        np.random.seed(seed_base + ep)
        obs = env.reset()
        ep_return = 0.0
        ep_len = 0
        for _ in range(max_steps):
            obs_norm = obs_rms.normalize(obs, clip=obs_norm_clip)
            with torch.no_grad():
                obs_t = torch.tensor(obs_norm, dtype=torch.float32, device=device).unsqueeze(0)
                mu, _ = policy(obs_t)
                action = mu.squeeze(0).detach().cpu().numpy()
            action = np.clip(action, -1.0, 1.0)
            obs, reward, done, info = env.step(action)
            ep_return += reward
            ep_len += 1
            if done:
                if isinstance(info, dict) and info.get("reason") in {"still_success", "still_streak"}:
                    successes += 1
                break
        returns.append(ep_return)
        lengths.append(ep_len)

    np.random.set_state(rng_state)
    if was_training:
        policy.train()

    return {
        "success_rate": float(successes) / float(max(1, episodes)),
        "mean_return": float(np.mean(returns)) if returns else 0.0,
        "mean_len": float(np.mean(lengths)) if lengths else 0.0,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO policy for Stewart platform.")
    parser.add_argument("--model", default="model.xml", help="Path to MuJoCo XML model")
    parser.add_argument("--fast-model", action="store_true", help="Use simplified training model")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Training device")
    parser.add_argument("--epochs", type=int, default=2000, help="Number of training epochs")
    parser.add_argument(
        "--steps-per-rollout",
        type=int,
        default=1024,
        help="Total transitions collected per epoch across all environments",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=100,
        help="Number of parallel Stewart systems (10x10 => 100)",
    )
    parser.add_argument("--minibatch-size", type=int, default=128, help="PPO minibatch size")
    parser.add_argument("--gpu-batch-size", type=int, default=128, help="Max samples moved to GPU per optimization step")
    parser.add_argument("--update-epochs", type=int, default=5, help="PPO optimization epochs")
    parser.add_argument("--log-every", type=int, default=5, help="Log every N epochs")
    parser.add_argument("--save-every", type=int, default=10, help="Save checkpoint every N epochs")

    parser.add_argument("--eval-every", type=int, default=25, help="Evaluate policy every N epochs")
    parser.add_argument("--eval-episodes", type=int, default=30, help="Episodes per evaluation")
    parser.add_argument("--eval-max-steps", type=int, default=1200, help="Max steps per eval episode")
    parser.add_argument("--eval-seed", type=int, default=1234, help="Evaluation seed base")

    parser.add_argument("--seed", type=int, default=42, help="Single training seed")
    parser.add_argument("--seeds", default="", help="Comma-separated seed list, e.g. 11,22,33")
    parser.add_argument("--run-name", default="", help="TensorBoard run name override")

    parser.add_argument("--lr-start", type=float, default=1.0e-4, help="Initial learning rate")
    parser.add_argument("--lr-end", type=float, default=2.0e-5, help="Final learning rate")
    parser.add_argument("--target-kl", type=float, default=0.012, help="Early stop when approx KL exceeds this")
    parser.add_argument("--ent-coef", type=float, default=1e-4, help="Entropy coefficient")
    parser.add_argument("--clip-eps", type=float, default=0.15, help="PPO clip epsilon")
    parser.add_argument("--action-std-start", type=float, default=0.30, help="Initial exploration std")
    parser.add_argument("--action-std-end", type=float, default=0.12, help="Final exploration std")
    parser.add_argument("--reward-clip", type=float, default=10.0, help="Clip rewards to +/- this value")
    parser.add_argument("--obs-norm-clip", type=float, default=10.0, help="Clip normalized observations")
    parser.add_argument("--curriculum-epochs", type=int, default=1600, help="Epochs for staged curriculum")
    parser.add_argument("--max-episode-steps", type=int, default=600, help="Timeout steps per episode")
    parser.add_argument("--timeout-penalty", type=float, default=-0.6, help="Terminal penalty on timeout")

    parser.add_argument(
        "--exp",
        default="baseline",
        choices=["baseline", "vel_up", "time_up", "vel_time_up"],
        help="Experiment preset with only 1-2 reward params changed",
    )
    parser.add_argument("--k-vel", type=float, default=None, help="Override env k_vel")
    parser.add_argument("--k-time", type=float, default=None, help="Override env k_time")
    parser.add_argument("--k-action", type=float, default=None, help="Override env k_action (control energy penalty)")
    return parser.parse_args()


def parse_seed_list(args):
    if args.seeds.strip():
        seeds = []
        for item in args.seeds.split(","):
            item = item.strip()
            if not item:
                continue
            seeds.append(int(item))
        if not seeds:
            seeds = [args.seed]
        return seeds
    return [args.seed]


def train_once(args, seed, device, multi_seed=False):
    set_global_seed(seed)

    model_path = "model_train.xml" if args.fast_model else args.model
    requested_num_envs = max(1, int(args.num_envs))
    num_envs = requested_num_envs
    while True:
        try:
            vec_env = VecStewartEnv(model_path, num_envs=num_envs)
            break
        except Exception as exc:
            msg = str(exc).lower()
            is_mem_err = (
                "out of memory" in msg
                or "memory allocation" in msg
                or "bad_alloc" in msg
            )
            if (not is_mem_err) or num_envs <= 1:
                raise
            prev = num_envs
            num_envs = max(1, num_envs // 2)
            print(
                f"[warn] env init memory failed with num_envs={prev}, fallback to {num_envs}"
            )
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
    env = vec_env.envs[0]
    eval_env = StewartEnv(model_path)
    for env_i in vec_env.envs:
        env_i.max_episode_steps = int(args.max_episode_steps)
        env_i.timeout_penalty = float(args.timeout_penalty)
    eval_env.max_episode_steps = int(args.max_episode_steps)
    eval_env.timeout_penalty = float(args.timeout_penalty)

    exp_presets = {
        "baseline": {"k_vel": 0.45, "k_time": 0.005, "k_action": 0.0},
        "vel_up": {"k_vel": 0.55, "k_time": 0.005, "k_action": 0.0},
        "time_up": {"k_vel": 0.45, "k_time": 0.010, "k_action": 0.0},
        "vel_time_up": {"k_vel": 0.55, "k_time": 0.010, "k_action": 0.0},
    }
    preset = exp_presets[args.exp]
    env.k_vel = preset["k_vel"]
    env.k_time = preset["k_time"]
    env.k_action = preset["k_action"]
    if args.k_vel is not None:
        env.k_vel = float(args.k_vel)
    if args.k_time is not None:
        env.k_time = float(args.k_time)
    if args.k_action is not None:
        env.k_action = float(args.k_action)

    for env_i in vec_env.envs[1:]:
        sync_env_params(env, env_i)

    obs_batch = vec_env.reset()
    obs_dim = obs_batch.shape[1]
    obs_rms = RunningMeanStd(shape=(obs_dim,))
    obs_rms.update(obs_batch)

    policy = Policy(obs_dim).to(device)
    value_net = ValueNet(obs_dim).to(device)
    trainable_params = [p for p in policy.parameters() if p.requires_grad] + list(value_net.parameters())
    optimizer = optim.Adam(trainable_params, lr=args.lr_start)

    gamma = 0.99
    gae_lambda = 0.95
    clip_eps = float(args.clip_eps)
    vf_coef = 0.5
    max_grad_norm = 0.5

    run_name = args.run_name.strip()
    if not run_name:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{args.exp}_kv{env.k_vel:.2f}_kt{env.k_time:.3f}_{stamp}"
    if multi_seed:
        run_name = f"{run_name}_s{seed}"

    writer = SummaryWriter(f"runs/stewart/{run_name}")

    suffix = f"_s{seed}" if multi_seed else ""
    ckpt_latest = f"policy{suffix}.pt"
    ckpt_train_best = f"policy_best{suffix}.pt"
    ckpt_eval_best = f"policy_eval_best{suffix}.pt"

    print(
        f"[train] seed={seed} exp={args.exp} model={model_path} "
        f"num_envs={num_envs}"
        f"{'(requested=' + str(requested_num_envs) + ')' if num_envs != requested_num_envs else ''} "
        f"k_vel={env.k_vel:.3f} k_time={env.k_time:.3f} k_action={env.k_action:.3f} "
        f"still_xy={env.still_xy:.3f} still_vel={env.still_vel:.3f} "
        f"still_top_ang={env.still_top_ang_vel:.3f} "
        f"max_ep_steps={env.max_episode_steps} "
        f"steps_per_rollout={args.steps_per_rollout} "
        f"minibatch={args.minibatch_size} gpu_batch={args.gpu_batch_size} run={run_name}"
    )

    best_success = -1.0
    best_return = -1e9
    best_eval_success = -1.0
    best_eval_return = -1e9

    for epoch in range(args.epochs):
        lr_frac = float(epoch) / float(max(1, args.epochs - 1))
        lr_now = args.lr_start + lr_frac * (args.lr_end - args.lr_start)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        std_frac = float(epoch) / float(max(1, args.epochs - 1))
        action_std_now = args.action_std_start + std_frac * (args.action_std_end - args.action_std_start)
        action_std_now = float(max(1e-3, action_std_now))
        with torch.no_grad():
            policy.log_std.fill_(np.log(action_std_now))

        apply_staged_curriculum(env, epoch, args.curriculum_epochs)
        for env_i in vec_env.envs[1:]:
            sync_env_params(env, env_i)

        obs_buf = []
        act_buf = []
        logp_buf = []
        rew_train_buf = []
        rew_raw_buf = []
        done_buf = []
        val_buf = []
        reward_term_sum = {}
        reward_term_count = {}

        obs_batch = vec_env.reset()
        obs_rms.update(obs_batch)

        ep_returns = []
        ep_successes = 0
        ep_count = 0
        ep_return_running = np.zeros((num_envs,), dtype=np.float32)

        transitions_collected = 0
        while transitions_collected < args.steps_per_rollout:
            obs_norm_batch = obs_rms.normalize(obs_batch, clip=args.obs_norm_clip)
            obs_t = torch.tensor(obs_norm_batch, dtype=torch.float32, device=device)
            with torch.no_grad():
                mu, std = policy(obs_t)
                dist = torch.distributions.Normal(mu, std)
                act = dist.sample()
                logp = dist.log_prob(act).sum(-1)
                value = value_net(obs_t)

            action_batch = act.detach().cpu().numpy()
            next_obs_batch, reward_raw_batch, done_batch, info_batch = vec_env.step(action_batch)
            obs_rms.update(next_obs_batch)

            if args.reward_clip > 0:
                reward_train_batch = np.clip(
                    reward_raw_batch, -args.reward_clip, args.reward_clip
                ).astype(np.float32)
            else:
                reward_train_batch = reward_raw_batch.astype(np.float32)

            obs_buf.append(obs_norm_batch.astype(np.float32))
            act_buf.append(action_batch.astype(np.float32))
            logp_buf.append(logp.detach().cpu().numpy().astype(np.float32))
            rew_train_buf.append(reward_train_batch)
            rew_raw_buf.append(reward_raw_batch.astype(np.float32))
            done_buf.append(done_batch.astype(np.float32))
            val_buf.append(value.detach().cpu().numpy().astype(np.float32))

            for info in info_batch:
                if isinstance(info, dict):
                    terms = info.get("reward_terms")
                    if isinstance(terms, dict):
                        for key, value_term in terms.items():
                            try:
                                term_value = float(value_term)
                            except (TypeError, ValueError):
                                continue
                            reward_term_sum[key] = reward_term_sum.get(key, 0.0) + term_value
                            reward_term_count[key] = reward_term_count.get(key, 0) + 1

            ep_return_running += reward_raw_batch
            for env_idx, done_val in enumerate(done_batch):
                if done_val >= 0.5:
                    ep_returns.append(float(ep_return_running[env_idx]))
                    ep_count += 1
                    info = info_batch[env_idx]
                    if isinstance(info, dict) and info.get("reason") in {"still_success", "still_streak"}:
                        ep_successes += 1
                    ep_return_running[env_idx] = 0.0
                    reset_obs = vec_env.reset_at(env_idx)
                    next_obs_batch[env_idx] = reset_obs
                    obs_rms.update(reset_obs)

            obs_batch = next_obs_batch
            transitions_collected += num_envs

        last_obs_norm = obs_rms.normalize(obs_batch, clip=args.obs_norm_clip)
        with torch.no_grad():
            last_value = value_net(
                torch.tensor(last_obs_norm, dtype=torch.float32, device=device)
            ).detach().cpu().numpy().astype(np.float32)

        adv, returns = compute_gae(
            np.asarray(rew_train_buf, dtype=np.float32),
            np.asarray(val_buf, dtype=np.float32),
            np.asarray(done_buf, dtype=np.float32),
            last_value,
            gamma,
            gae_lambda,
        )
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_arr = np.asarray(obs_buf, dtype=np.float32).reshape(-1, obs_dim)
        act_arr = np.asarray(act_buf, dtype=np.float32).reshape(-1, 6)
        logp_arr = np.asarray(logp_buf, dtype=np.float32).reshape(-1)
        adv_arr = np.asarray(adv, dtype=np.float32).reshape(-1)
        ret_arr = np.asarray(returns, dtype=np.float32).reshape(-1)
        rew_raw_arr = np.asarray(rew_raw_buf, dtype=np.float32).reshape(-1)
        rew_train_arr = np.asarray(rew_train_buf, dtype=np.float32).reshape(-1)

        # Keep rollout buffers on CPU and move only minibatches to GPU.
        # This reduces peak GPU memory and avoids frequent OOM.
        obs_tensor = torch.tensor(obs_arr, dtype=torch.float32)
        act_tensor = torch.tensor(act_arr, dtype=torch.float32)
        logp_old = torch.tensor(logp_arr, dtype=torch.float32)
        adv_tensor = torch.tensor(adv_arr, dtype=torch.float32)
        ret_tensor = torch.tensor(ret_arr, dtype=torch.float32)

        n = obs_arr.shape[0]
        idx = np.arange(n)
        adaptive_gpu_batch = int(max(16, min(args.gpu_batch_size, args.minibatch_size)))

        approx_kls = []
        policy_loss_val = 0.0
        value_loss_val = 0.0
        entropy_val = 0.0
        early_stop = False
        epochs_used = 0

        for _ in range(args.update_epochs):
            np.random.shuffle(idx)
            epochs_used += 1
            for start in range(0, n, args.minibatch_size):
                mb_idx = idx[start:start + args.minibatch_size]
                sub_start = 0
                while sub_start < len(mb_idx):
                    sub_bs = min(adaptive_gpu_batch, len(mb_idx) - sub_start)
                    sub_idx = mb_idx[sub_start:sub_start + sub_bs]
                    try:
                        mb_obs = obs_tensor[sub_idx].to(device, non_blocking=True)
                        mb_act = act_tensor[sub_idx].to(device, non_blocking=True)
                        mb_logp_old = logp_old[sub_idx].to(device, non_blocking=True)
                        mb_adv = adv_tensor[sub_idx].to(device, non_blocking=True)
                        mb_ret = ret_tensor[sub_idx].to(device, non_blocking=True)

                        mu, std = policy(mb_obs)
                        dist = torch.distributions.Normal(mu, std)
                        logp = dist.log_prob(mb_act).sum(-1)
                        entropy = dist.entropy().sum(-1).mean()
                        value = value_net(mb_obs)

                        ratio = torch.exp(logp - mb_logp_old)
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                        policy_loss = -torch.min(surr1, surr2).mean()
                        value_loss = 0.5 * (mb_ret - value).pow(2).mean()
                        loss = policy_loss + vf_coef * value_loss - args.ent_coef * entropy
                        policy_loss_val = float(policy_loss.detach().item())
                        value_loss_val = float(value_loss.detach().item())
                        entropy_val = float(entropy.detach().item())

                        logratio = logp - mb_logp_old
                        approx_kl = float((((torch.exp(logratio) - 1.0) - logratio)).mean().item())
                        approx_kls.append(approx_kl)
                        if args.target_kl > 0 and approx_kl > args.target_kl:
                            early_stop = True
                            break

                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            list(policy.parameters()) + list(value_net.parameters()),
                            max_grad_norm,
                        )
                        optimizer.step()

                        # Release per-minibatch tensors early to reduce peak memory.
                        del mb_obs, mb_act, mb_logp_old, mb_adv, mb_ret, mu, std, dist, logp, entropy, value
                        del ratio, surr1, surr2, policy_loss, value_loss, loss, logratio
                        sub_start += sub_bs
                    except RuntimeError as exc:
                        if device.type == "cuda" and "out of memory" in str(exc).lower():
                            torch.cuda.empty_cache()
                            gc.collect()
                            optimizer.zero_grad(set_to_none=True)
                            if adaptive_gpu_batch > 16:
                                adaptive_gpu_batch = max(16, adaptive_gpu_batch // 2)
                                print(
                                    f"[warn] CUDA OOM at epoch {epoch}, reduce gpu_batch_size to {adaptive_gpu_batch}"
                                )
                                continue
                        raise

                if early_stop:
                    break

            if early_stop:
                break

        mean_return = float(np.mean(ep_returns)) if ep_returns else float(np.mean(ep_return_running))
        success_rate = float(ep_successes) / float(ep_count) if ep_count > 0 else float("nan")
        approx_kl_mean = float(np.mean(approx_kls)) if approx_kls else 0.0

        writer.add_scalar("return/mean_ep", mean_return, epoch)
        if ep_count > 0:
            writer.add_scalar("success/rate", success_rate, epoch)
        writer.add_scalar("episode/ep_count", float(ep_count), epoch)
        writer.add_scalar("reward/step_mean_raw", float(np.mean(rew_raw_arr)), epoch)
        writer.add_scalar("reward/step_std_raw", float(np.std(rew_raw_arr)), epoch)
        writer.add_scalar("reward/step_mean_train", float(np.mean(rew_train_arr)), epoch)
        writer.add_scalar("reward/step_std_train", float(np.std(rew_train_arr)), epoch)
        for key in sorted(reward_term_sum.keys()):
            count = reward_term_count.get(key, 0)
            if count > 0:
                writer.add_scalar(f"reward_terms/{key}", reward_term_sum[key] / count, epoch)
        writer.add_scalar("return/raw_batch", float(np.sum(rew_raw_arr)), epoch)
        writer.add_scalar("loss/policy", policy_loss_val, epoch)
        writer.add_scalar("loss/value", value_loss_val, epoch)
        writer.add_scalar("entropy", entropy_val, epoch)
        writer.add_scalar("train/lr", lr_now, epoch)
        writer.add_scalar("train/action_std", action_std_now, epoch)
        writer.add_scalar("train/approx_kl", approx_kl_mean, epoch)
        writer.add_scalar("train/ppo_early_stop", 1.0 if early_stop else 0.0, epoch)
        writer.add_scalar("train/update_epochs_used", float(epochs_used), epoch)
        writer.add_scalar("train/gpu_batch_size", float(adaptive_gpu_batch), epoch)

        eval_text = ""
        if args.eval_every > 0 and (epoch % args.eval_every == 0):
            sync_env_params(env, eval_env)
            eval_metrics = evaluate_policy(
                policy=policy,
                env=eval_env,
                device=device,
                obs_rms=obs_rms,
                obs_norm_clip=args.obs_norm_clip,
                episodes=args.eval_episodes,
                max_steps=args.eval_max_steps,
                seed_base=args.eval_seed + epoch * 1000 + seed * 100000,
            )
            eval_success = eval_metrics["success_rate"]
            eval_return = eval_metrics["mean_return"]
            eval_len = eval_metrics["mean_len"]
            writer.add_scalar("eval/success_rate", eval_success, epoch)
            writer.add_scalar("eval/mean_return", eval_return, epoch)
            writer.add_scalar("eval/mean_len", eval_len, epoch)
            eval_text = (
                f" eval_success={eval_success:.2%}"
                f" eval_return={eval_return:.1f}"
                f" eval_len={eval_len:.1f}"
            )

            better_eval = False
            if eval_success > best_eval_success + 1e-9:
                better_eval = True
            elif abs(eval_success - best_eval_success) <= 1e-9 and eval_return > best_eval_return:
                better_eval = True
            if better_eval:
                best_eval_success = eval_success
                best_eval_return = eval_return
                save_policy_with_obs_norm(
                    ckpt_eval_best,
                    policy=policy,
                    obs_rms=obs_rms,
                    obs_norm_clip=args.obs_norm_clip,
                )

        if epoch % max(1, args.log_every) == 0:
            success_text = f"{success_rate:.2%}" if ep_count > 0 else "N/A(ep_count=0)"
            print(
                f"[{epoch}] return_mean_ep={mean_return:.2f} "
                f"batch_return={np.sum(rew_raw_arr):.2f} "
                f"success_rate={success_text} "
                f"ep_count={ep_count} "
                f"kl={approx_kl_mean:.4f} "
                f"lr={lr_now:.6f}"
                f" std={action_std_now:.3f}"
                f" gpu_bs={adaptive_gpu_batch}"
                f"{eval_text}"
            )

        if ep_count > 0:
            better = False
            if success_rate > best_success + 1e-9:
                better = True
            elif abs(success_rate - best_success) <= 1e-9 and mean_return > best_return:
                better = True
            if better:
                best_success = success_rate
                best_return = mean_return
                save_policy_with_obs_norm(
                    ckpt_train_best,
                    policy=policy,
                    obs_rms=obs_rms,
                    obs_norm_clip=args.obs_norm_clip,
                )

        if epoch % max(1, args.save_every) == 0:
            save_policy_with_obs_norm(
                ckpt_latest,
                policy=policy,
                obs_rms=obs_rms,
                obs_norm_clip=args.obs_norm_clip,
            )

        # Periodic memory cleanup for long runs.
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if epoch % 20 == 0:
            gc.collect()

    writer.close()
    return {
        "seed": seed,
        "run_name": run_name,
        "best_eval_success": best_eval_success,
        "best_eval_return": best_eval_return,
        "best_eval_path": ckpt_eval_best,
    }


def main():
    args = parse_args()
    seeds = parse_seed_list(args)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            print("[train] CUDA requested but not available, falling back to CPU.")
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    print(f"[train] device={device} seeds={seeds}")

    results = []
    multi_seed = len(seeds) > 1
    for seed in seeds:
        result = train_once(args, seed=seed, device=device, multi_seed=multi_seed)
        results.append(result)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    if len(results) > 1:
        best = max(results, key=lambda r: (r["best_eval_success"], r["best_eval_return"]))
        if best["best_eval_path"]:
            shutil.copyfile(best["best_eval_path"], "policy_eval_best.pt")
            src_sidecar = f"{best['best_eval_path']}.obsnorm.npz"
            if os.path.exists(src_sidecar):
                shutil.copyfile(src_sidecar, "policy_eval_best.pt.obsnorm.npz")
            print(
                f"[train] seed sweep best seed={best['seed']} "
                f"eval_success={best['best_eval_success']:.2%} "
                f"eval_return={best['best_eval_return']:.2f}"
            )


if __name__ == "__main__":
    main()
