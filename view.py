# view.py
import argparse
import os
import time
import torch
import torch.nn as nn
import numpy as np
import motrixsim as mtx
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


def parse_args():
    parser = argparse.ArgumentParser(description="Run trained policy demo with optional recording.")
    parser.add_argument("--model", default="model.xml", help="Path to MuJoCo XML model")
    parser.add_argument("--fast-model", action="store_true", help="Use simplified training model")
    parser.add_argument("--policy", default="policy_eval_best.pt", help="Path to trained policy weights")
    parser.add_argument("--duration", type=float, default=0.0, help="Demo duration in seconds (0 = infinite)")
    parser.add_argument("--record", action="store_true", help="Record demo to a video file")
    parser.add_argument("--output", default="demo.mp4", help="Output video path when recording")
    parser.add_argument("--fps", type=int, default=30, help="Recording FPS")
    parser.add_argument("--monitor", type=int, default=1, help="Monitor index for screen capture (mss)")
    parser.add_argument(
        "--obs-norm",
        default="",
        help="Path to obs norm stats npz (default: <policy>.obsnorm.npz)",
    )
    parser.add_argument(
        "--no-obs-norm",
        action="store_true",
        help="Disable observation normalization in inference",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model_path = "model_train.xml" if args.fast_model else args.model
    env = StewartEnv(model_path)
    obs = env.reset(spawn_ball=False, settle_time=0.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = Policy(obs.shape[0]).to(device)
    ckpt = torch.load(args.policy, map_location=device)
    state_dict = ckpt["policy_state_dict"] if isinstance(ckpt, dict) and "policy_state_dict" in ckpt else ckpt
    policy.load_state_dict(state_dict)
    policy.eval()

    obs_norm_mean = None
    obs_norm_var = None
    obs_norm_clip = 10.0
    if not args.no_obs_norm:
        obs_norm_path = args.obs_norm.strip() if args.obs_norm.strip() else f"{args.policy}.obsnorm.npz"
        if os.path.exists(obs_norm_path):
            try:
                npz = np.load(obs_norm_path)
                mean = np.asarray(npz["mean"], dtype=np.float32)
                var = np.asarray(npz["var"], dtype=np.float32)
                clip_arr = npz["clip"] if "clip" in npz else np.array([10.0], dtype=np.float32)
                clip = float(np.asarray(clip_arr).reshape(-1)[0])
                if mean.shape[0] == obs.shape[0] and var.shape[0] == obs.shape[0]:
                    obs_norm_mean = mean
                    obs_norm_var = np.maximum(var, 1e-12).astype(np.float32)
                    obs_norm_clip = clip
                    print(f"[view] loaded obs norm stats: {obs_norm_path}")
                else:
                    print(
                        f"[view] obs norm shape mismatch ({mean.shape[0]} vs obs_dim={obs.shape[0]}), "
                        "fallback to raw obs"
                    )
            except Exception as exc:
                print(f"[view] failed to load obs norm stats: {exc}. fallback to raw obs")
        else:
            print(
                f"[view] obs norm stats not found: {obs_norm_path}. "
                "fallback to raw obs (may differ from eval behavior)."
            )

    render = mtx.render.RenderApp()
    render.launch(env.model)
    render.sync(env.data)

    pre_show_steps = int(round(1.0 / 0.02))
    for _ in range(pre_show_steps):
        render.sync(env.data)
        time.sleep(0.02)

    env.spawn_ball()
    render.sync(env.data)

    writer = None
    sct = None
    monitor = None
    next_capture = None
    if args.record:
        try:
            import mss
            import imageio.v2 as imageio
        except Exception as exc:  # pragma: no cover
            raise SystemExit(
                "Recording requires 'mss' and 'imageio'. "
                "Install with: pip install mss imageio imageio-ffmpeg"
            ) from exc

        sct = mss.mss()
        if args.monitor < 1 or args.monitor >= len(sct.monitors):
            raise SystemExit(f"Invalid monitor index {args.monitor}. Available: 1..{len(sct.monitors)-1}")
        monitor = sct.monitors[args.monitor]
        writer = imageio.get_writer(args.output, fps=args.fps)
        next_capture = time.perf_counter()

    start_time = time.perf_counter()
    episode = 0
    episode_steps = 0
    episode_start = start_time
    dt = 0.02
    capture_dt = 1.0 / max(args.fps, 1)

    while True:
        obs_model = obs
        if obs_norm_mean is not None and obs_norm_var is not None:
            obs_model = (obs_model - obs_norm_mean) / np.sqrt(obs_norm_var + 1e-8)
            if obs_norm_clip > 0:
                obs_model = np.clip(obs_model, -obs_norm_clip, obs_norm_clip)

        with torch.no_grad():
            obs_t = torch.tensor(obs_model, dtype=torch.float32, device=device).unsqueeze(0)
            act, _ = policy(obs_t)
            action = act.squeeze(0).detach().cpu().numpy()
            action = np.clip(action, -1, 1)

        obs, reward, done, info = env.step(action)
        episode_steps += 1
        render.sync(env.data)

        now = time.perf_counter()
        if writer is not None and now >= next_capture:
            frame = np.array(sct.grab(monitor))  # BGRA
            frame = frame[:, :, :3][:, :, ::-1]  # to RGB
            writer.append_data(frame)
            next_capture = now + capture_dt

        if args.duration > 0.0 and (now - start_time) >= args.duration:
            break

        time.sleep(dt)
        if done:
            now = time.perf_counter()
            reason = info.get("reason") if isinstance(info, dict) else None
            rel_xy = info.get("rel_xy") if isinstance(info, dict) else None
            still_dist_text = ""
            if (
                reason in {"still_break", "still_hold", "still_success", "still_streak"}
                and isinstance(rel_xy, (int, float, np.floating))
            ):
                still_dist_text = f" still_center_dist={float(rel_xy):.4f}m"
            print(
                f"[episode {episode}] steps={episode_steps} "
                f"duration={now - episode_start:.2f}s reason={reason}"
                f"{still_dist_text}"
            )
            episode += 1
            episode_steps = 0
            episode_start = now
            obs = env.reset()

    if writer is not None:
        writer.close()
    if sct is not None:
        sct.close()


if __name__ == "__main__":
    main()
