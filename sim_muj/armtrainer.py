import argparse
import os
from pathlib import Path
import sys
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from env import ArmPickEnv


def make_env(
    mode: str,
    target_color: str,
    domain_rand: bool,
    render_mode: str | None,
    seed: int,
    rank: int,
):
    def _init():
        env = ArmPickEnv(
            mode=mode,
            target_color=target_color,
            domain_rand=domain_rand,
            render_mode=render_mode,
        )
        env = Monitor(env, info_keywords=("is_success",))
        env.reset(seed=seed + rank)
        return env

    return _init


class SuccessEvalCallback(BaseCallback):
    def __init__(
        self,
        eval_env: ArmPickEnv,
        target_color: str,
        eval_freq: int,
        n_eval_episodes: int,
        save_path: Path,
        seed: int = 1000,
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.target_color = target_color
        self.eval_freq = max(1, eval_freq)
        self.n_eval_episodes = n_eval_episodes
        self.save_path = save_path
        self.seed = seed
        self.best_score = (-1.0, -np.inf)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        colors = ("red", "green", "blue")
        successes = []
        rewards = []
        lengths = []
        goal_errs = []

        for ep in range(self.n_eval_episodes):
            opts = {"color": colors[ep % 3]} if self.target_color == "all" else None
            obs, _ = self.eval_env.reset(seed=self.seed + ep, options=opts)
            done = False
            ep_r = 0.0
            ep_len = 0
            info = {}
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = self.eval_env.step(action)
                ep_r += float(r)
                ep_len += 1
                done = term or trunc
            successes.append(bool(info.get("is_success", False)))
            rewards.append(ep_r)
            lengths.append(ep_len)
            goal_errs.append(float(info.get("dist_cube_goal", 0.0)) * 1000.0)

        sr = 100.0 * float(np.mean(successes))
        mean_r = float(np.mean(rewards))
        mean_l = float(np.mean(lengths))
        mean_err = float(np.mean(goal_errs))

        self.logger.record("eval/success_rate", sr)
        self.logger.record("eval/mean_reward", mean_r)
        self.logger.record("eval/mean_ep_length", mean_l)
        self.logger.record("eval/mean_goal_err_mm", mean_err)
        print(
            f"[Eval @ {self.num_timesteps:7d} steps] "
            f"success={sr:5.1f}% | reward={mean_r:6.2f} | steps={mean_l:5.1f} | goal_err={mean_err:5.1f} mm"
        )

        score = (sr, mean_r)
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.save_path / "best_model")
            print(f"  -> New best model saved to {self.save_path / 'best_model.zip'}")

        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["residual", "pure_rl"], default="residual")
    parser.add_argument("--color", choices=["all", "red", "green", "blue"], default="all")
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-freq", type=int, default=6000)
    parser.add_argument("--eval-episodes", type=int, default=15)
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.envs > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        if args.render:
            print("Disabling --render when --envs > 1. Use armeval.py --render to watch checkpoints.")
            args.render = False

    run_name = args.name or f"{args.mode}_{args.color}_{'dr' if args.domain_rand else 'clean'}_{args.envs}env"
    run_dir = SCRIPT_DIR / "runs" / run_name
    ckpt_dir = run_dir / "checkpoints"
    tb_dir = run_dir / "tb"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    render_mode = "human" if args.render else None
    env_fns = [
        make_env(args.mode, args.color, args.domain_rand, render_mode, args.seed, i)
        for i in range(args.envs)
    ]
    vec_env = SubprocVecEnv(env_fns) if args.envs > 1 else DummyVecEnv(env_fns)
    eval_env = ArmPickEnv(
        mode=args.mode,
        target_color=args.color,
        domain_rand=args.domain_rand,
        render_mode=None,
    )

    if args.resume is not None:
        print(f"Resuming policy from {args.resume}")
        model = PPO.load(
            args.resume,
            env=vec_env,
            device=args.device,
            tensorboard_log=str(tb_dir),
            custom_objects={"learning_rate": args.lr, "n_steps": args.n_steps, "batch_size": args.batch_size},
        )
    else:
        log_std_init = -1.5 if args.mode == "residual" else -0.5
        policy_kwargs = dict(net_arch=[128, 128], log_std_init=log_std_init)
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=policy_kwargs,
            tensorboard_log=str(tb_dir),
            device=args.device,
            seed=args.seed,
            verbose=1,
        )

    callbacks = [
        SuccessEvalCallback(
            eval_env=eval_env,
            target_color=args.color,
            eval_freq=max(1, args.eval_freq // args.envs),
            n_eval_episodes=args.eval_episodes,
            save_path=run_dir,
            seed=args.seed + 1000,
        ),
        CheckpointCallback(
            save_freq=max(1, 30000 // args.envs),
            save_path=str(ckpt_dir),
            name_prefix="ppo",
        ),
    ]

    try:
        model.learn(
            total_timesteps=args.steps,
            callback=callbacks,
            reset_num_timesteps=(args.resume is None),
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\nTraining interrupted early. Saving current weights...")
    finally:
        final_path = run_dir / "final_model"
        model.save(final_path)
        print(f"Saved final model -> {final_path}.zip")
        eval_env.close()
        if not args.render:
            vec_env.close()

    if args.render:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()