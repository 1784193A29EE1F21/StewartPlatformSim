# train.py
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
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, x):
        mu = self.net(x)
        std = torch.exp(self.log_std)
        return mu, std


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

    def forward(self, x):
        return self.net(x).squeeze(-1)


def compute_gae(rewards, values, dones, last_value, gamma, lam):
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[train] device={device}")

env = StewartEnv("model.xml")
obs = env.reset()
obs_dim = obs.shape[0]

policy = Policy(obs_dim).to(device)
value_net = ValueNet(obs_dim).to(device)
optimizer = optim.Adam(list(policy.parameters()) + list(value_net.parameters()), lr=3e-4)

gamma = 0.99
gae_lambda = 0.95
clip_eps = 0.2
update_epochs = 6
steps_per_rollout = 1024
minibatch_size = 256
vf_coef = 0.5
ent_coef = 0.001
max_grad_norm = 0.5

writer = SummaryWriter("runs/stewart")
global_step = 0

for epoch in range(2000):
    obs_buf = []
    act_buf = []
    logp_buf = []
    rew_buf = []
    done_buf = []
    val_buf = []

    obs = env.reset()
    ep_returns = []
    ep_return = 0.0
    ep_len = 0

    for _ in range(steps_per_rollout):
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            mu, std = policy(obs_t)
            dist = torch.distributions.Normal(mu, std)
            act = dist.sample()
            logp = dist.log_prob(act).sum(-1)
            value = value_net(obs_t)

        action = act.squeeze(0).cpu().numpy()
        next_obs, reward, done, info = env.step(action)

        obs_buf.append(obs)
        act_buf.append(action)
        logp_buf.append(logp.item())
        rew_buf.append(reward)
        done_buf.append(float(done))
        val_buf.append(value.item())

        ep_return += reward
        ep_len += 1
        global_step += 1

        obs = next_obs
        if done:
            ep_returns.append(ep_return)
            ep_return = 0.0
            ep_len = 0
            obs = env.reset()

    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        last_value = value_net(obs_t).item()

    adv, returns = compute_gae(
        np.array(rew_buf, dtype=np.float32),
        np.array(val_buf, dtype=np.float32),
        np.array(done_buf, dtype=np.float32),
        last_value,
        gamma,
        gae_lambda,
    )

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    obs_tensor = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
    act_tensor = torch.tensor(np.array(act_buf), dtype=torch.float32, device=device)
    logp_old = torch.tensor(np.array(logp_buf), dtype=torch.float32, device=device)
    adv_tensor = torch.tensor(adv, dtype=torch.float32, device=device)
    ret_tensor = torch.tensor(returns, dtype=torch.float32, device=device)

    n = len(obs_buf)
    idx = np.arange(n)

    for _ in range(update_epochs):
        np.random.shuffle(idx)
        for start in range(0, n, minibatch_size):
            mb_idx = idx[start:start + minibatch_size]
            mb_obs = obs_tensor[mb_idx]
            mb_act = act_tensor[mb_idx]
            mb_logp_old = logp_old[mb_idx]
            mb_adv = adv_tensor[mb_idx]
            mb_ret = ret_tensor[mb_idx]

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
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(policy.parameters()) + list(value_net.parameters()),
                max_grad_norm,
            )
            optimizer.step()

    mean_return = float(np.mean(ep_returns)) if ep_returns else ep_return
    writer.add_scalar("return/mean_ep", mean_return, epoch)
    writer.add_scalar("return/raw_batch", float(np.sum(rew_buf)), epoch)
    writer.add_scalar("loss/policy", policy_loss.item(), epoch)
    writer.add_scalar("loss/value", value_loss.item(), epoch)
    writer.add_scalar("entropy", entropy.item(), epoch)

    if epoch % 20 == 0:
        print(f"[{epoch}] return_mean_ep={mean_return:.2f} batch_return={np.sum(rew_buf):.2f}")

    if epoch % 10 == 0:
        torch.save(policy.state_dict(), "policy.pt")

writer.close()
