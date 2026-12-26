import argparse
import os
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from stable_baselines3 import PPO

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env import ArmPickEnv, COLORS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["classical", "residual", "pure_rl"], default="residual")
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--color", choices=["all", *COLORS], default="all")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--delay", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode != "classical" and args.model is None:
        raise ValueError("--model is required for residual and pure_rl modes.")

    if args.render and args.video is not None:
        raise ValueError("Use either --render (live window) or --video (mp4 export), not both.")

    render_mode = "human" if args.render else ("rgb_array" if args.video is not None else None)
    env = ArmPickEnv(
        mode=args.mode,
        target_color=args.color,
        domain_rand=args.domain_rand,
        render_mode=render_mode,
    )

    model = PPO.load(args.model, device="cpu") if args.mode != "classical" else None

    writer = None
    if args.video is not None:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            25.0,
            (640, 480),
        )

    per_color = {c: [] for c in COLORS}
    successes = []
    rewards = []
    steps_list = []
    goal_errs_mm = []

    for ep in range(args.episodes):
        opts = {"color": COLORS[ep % len(COLORS)]} if args.color == "all" else None
        obs, reset_info = env.reset(seed=args.seed + ep, options=opts)
        active_c = reset_info["color"]
        size_mm = reset_info["cube_size_mm"]
        done = False
        ep_r = 0.0
        ep_steps = 0
        info = {}

        while not done:
            if model is None:
                action = np.zeros(6, dtype=np.float32)
            else:
                action, _ = model.predict(obs, deterministic=True)

            obs, r, term, trunc, info = env.step(action)
            ep_r += float(r)
            ep_steps += 1
            done = term or trunc

            if writer is not None:
                frame = env.render()
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            elif args.render:
                time.sleep(args.delay)

        ok = bool(info.get("is_success", False))
        goal_mm = float(info.get("dist_cube_goal", 0.0)) * 1000.0
        successes.append(ok)
        per_color[active_c].append(ok)
        rewards.append(ep_r)
        steps_list.append(ep_steps)
        goal_errs_mm.append(goal_mm)
        print(
            f"Ep {ep + 1:2d}/{args.episodes} [{active_c:6s} {size_mm:4.1f}mm] | ok={str(ok):5s} | "
            f"reward={ep_r:6.2f} | steps={ep_steps:3d} | goal_err={goal_mm:5.1f} mm"
        )

    if writer is not None:
        writer.release()
        print(f"Saved rollout video -> {args.video}")

    print("\n=== Evaluation Summary ===")
    print(f"  Mode         : {args.mode} ({'domain_rand' if args.domain_rand else 'clean'})")
    print(f"  Success Rate : {100.0 * np.mean(successes):.1f}% ({sum(successes)}/{args.episodes})")
    for c in COLORS:
        if per_color[c]:
            print(f"    - {c:6s}   : {100.0 * np.mean(per_color[c]):5.1f}% ({sum(per_color[c])}/{len(per_color[c])})")
    print(f"  Mean Reward  : {np.mean(rewards):.2f}")
    print(f"  Mean Steps   : {np.mean(steps_list):.1f}")
    print(f"  Mean Goal Err: {np.mean(goal_errs_mm):.1f} mm")

    if args.render:
        sys.stdout.flush()
        os._exit(0)
    env.close()


if __name__ == "__main__":
    main()