import argparse
from pathlib import Path
import sys
import cv2
import mujoco
import numpy as np
from stable_baselines3 import PPO

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cv import BGR_COLORS
from env import ArmPickEnv, COLORS, SCENE_XML


def parse_args() -> argparse.Namespace:
    default_model = SCRIPT_DIR / "runs" / "phaseB_360_8env" / "best_model.zip"
    default_out = SCRIPT_DIR / "runs" / "phaseB_360_8env" / "grid_3x3.mp4"
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["residual", "classical"], default="residual")
    parser.add_argument("--model", type=Path, default=default_model)
    parser.add_argument("--grid", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--camera", choices=["side_cam", "top_cam", "wrist_cam"], default="side_cam")
    parser.add_argument("--domain-rand", action="store_true")
    parser.add_argument("--out", type=Path, default=default_out)
    parser.add_argument("--seed", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    n_envs = args.grid * args.grid
    n_frames = int(round(args.seconds * args.fps))
    tile_w, tile_h = 320, 240
    banner_h = 44
    full_w = args.grid * tile_w
    full_h = banner_h + args.grid * tile_h

    policy = None
    if args.mode == "residual":
        if not args.model.exists():
            raise FileNotFoundError(f"Model not found: {args.model}")
        policy = PPO.load(args.model, device="cpu")

    envs = [
        ArmPickEnv(
            mode=args.mode,
            target_color="all",
            domain_rand=args.domain_rand,
            variable_size=True,
            render_mode=None,
        )
        for _ in range(n_envs)
    ]

    render_model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    render_data = mujoco.MjData(render_model)
    renderer = mujoco.Renderer(render_model, height=tile_h, width=tile_w)

    ep_counters = [0] * n_envs
    tile_ok = [0] * n_envs
    tile_color = [""] * n_envs
    tile_size = [0.0] * n_envs
    flash_timer = [0] * n_envs
    flash_ok = [False] * n_envs
    obs_list = []

    for i, env in enumerate(envs):
        c = COLORS[i % len(COLORS)]
        obs, info = env.reset(seed=args.seed + i, options={"color": c})
        obs_list.append(obs)
        tile_color[i] = info["color"]
        tile_size[i] = info["cube_size_mm"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.out),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(args.fps),
        (full_w, full_h),
    )

    total_eps = 0
    total_ok = 0
    err_history: list[float] = []

    for frame_idx in range(n_frames):
        if policy is not None:
            actions, _ = policy.predict(np.stack(obs_list, axis=0), deterministic=True)
        else:
            actions = np.zeros((n_envs, 6), dtype=np.float32)

        tiles = []
        for i, env in enumerate(envs):
            if flash_timer[i] > 0:
                flash_timer[i] -= 1
                if flash_timer[i] == 0:
                    ep_counters[i] += 1
                    next_c = COLORS[(i + ep_counters[i]) % len(COLORS)]
                    obs, info = env.reset(
                        seed=args.seed + i * 100 + ep_counters[i], options={"color": next_c}
                    )
                    obs_list[i] = obs
                    tile_color[i] = info["color"]
                    tile_size[i] = info["cube_size_mm"]
            else:
                obs, _, term, trunc, info = env.step(actions[i])
                obs_list[i] = obs
                if term or trunc:
                    ok = bool(info.get("is_success", False))
                    total_eps += 1
                    total_ok += int(ok)
                    tile_ok[i] += int(ok)
                    err_history.append(float(info.get("dist_cube_goal", 0.0)) * 1000.0)
                    flash_ok[i] = ok
                    flash_timer[i] = 10

            render_model.geom_size[:] = env.model.geom_size
            render_model.geom_rbound[:] = env.model.geom_rbound
            render_data.qpos[:] = env.data.qpos
            mujoco.mj_forward(render_model, render_data)
            renderer.update_scene(render_data, camera=args.camera)
            tile = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

            c = tile_color[i]
            cv2.rectangle(tile, (0, 0), (tile_w, 22), (18, 20, 24), -1)
            cv2.putText(
                tile,
                f"ARM {i + 1} | {c.upper()} {tile_size[i]:.0f}mm",
                (6, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                BGR_COLORS[c],
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                tile,
                f"OK:{tile_ok[i]}",
                (tile_w - 54, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (100, 235, 130),
                1,
                cv2.LINE_AA,
            )

            if flash_timer[i] > 0:
                bcol = (70, 235, 100) if flash_ok[i] else (60, 60, 235)
                cv2.rectangle(tile, (1, 1), (tile_w - 2, tile_h - 2), bcol, 3)
            else:
                cv2.rectangle(tile, (0, 0), (tile_w - 1, tile_h - 1), (45, 50, 58), 1)

            tiles.append(tile)

        rows = [
            np.hstack(tiles[r * args.grid : (r + 1) * args.grid])
            for r in range(args.grid)
        ]
        grid_img = np.vstack(rows)

        banner = np.full((banner_h, full_w, 3), (16, 18, 22), dtype=np.uint8)
        title = (
            f"6-DOF {'RESIDUAL RL' if args.mode == 'residual' else 'CLASSICAL IK'} | "
            f"{args.grid}x{args.grid} PARALLEL 360 RGBY ({'DR' if args.domain_rand else 'CLEAN'})"
        )
        sr = (100.0 * total_ok / total_eps) if total_eps > 0 else 0.0
        avg_err = float(np.mean(err_history)) if err_history else 0.0
        stats = f"SORTED: {total_ok}/{total_eps} ({sr:4.1f}%) | AVG ERR: {avg_err:4.1f} mm"

        cv2.putText(banner, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(banner, stats, (full_w - 355, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (95, 230, 130), 1, cv2.LINE_AA)

        writer.write(np.vstack([banner, grid_img]))
        if (frame_idx + 1) % 50 == 0 or frame_idx == n_frames - 1:
            print(f"[gridexp] Frame {frame_idx + 1:4d}/{n_frames} | sorted={total_ok}/{total_eps} ({sr:.1f}%)")

    writer.release()
    renderer.close()
    for env in envs:
        env.close()
    print(f"Saved {args.grid}x{args.grid} showcase video -> {args.out}")


if __name__ == "__main__":
    main()
