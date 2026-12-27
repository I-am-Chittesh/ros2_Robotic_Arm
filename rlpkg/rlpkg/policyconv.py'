import argparse
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO


PKG_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PKG_ROOT.parent
DEFAULT_MODEL = REPO_ROOT / "sim_muj" / "runs" / "phaseB_360_8env" / "best_model.zip"
DEFAULT_OUT = PKG_ROOT / "weights" / "phaseB_360_policy.npz"


def numpy_forward(weights: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
    x = np.asarray(obs, dtype=np.float32)
    n_layers = int(weights["n_hidden"])
    act_name = str(weights["activation"])
    for i in range(n_layers):
        x = x @ weights[f"w_{i}"].T + weights[f"b_{i}"]
        if act_name == "Tanh":
            x = np.tanh(x)
        elif act_name == "ReLU":
            x = np.maximum(0.0, x)
        else:
            raise ValueError(f"Unsupported activation: {act_name}")
    out = x @ weights["w_out"].T + weights["b_out"]
    return np.clip(out, -1.0, 1.0)


def convert(model_path: Path, out_path: Path) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"SB3 model not found: {model_path}")

    model = PPO.load(model_path, device="cpu")
    policy = model.policy
    policy.eval()

    weights: dict[str, np.ndarray] = {}
    layer_idx = 0
    act_name = "Tanh"

    for module in policy.mlp_extractor.policy_net:
        if isinstance(module, torch.nn.Linear):
            weights[f"w_{layer_idx}"] = module.weight.detach().cpu().numpy().astype(np.float32)
            weights[f"b_{layer_idx}"] = module.bias.detach().cpu().numpy().astype(np.float32)
            layer_idx += 1
        elif isinstance(module, (torch.nn.Tanh, torch.nn.ReLU)):
            act_name = module.__class__.__name__

    weights["w_out"] = policy.action_net.weight.detach().cpu().numpy().astype(np.float32)
    weights["b_out"] = policy.action_net.bias.detach().cpu().numpy().astype(np.float32)
    weights["n_hidden"] = np.array(layer_idx, dtype=np.int32)
    weights["activation"] = np.array(act_name)

    rng = np.random.default_rng(0)
    obs_dim = int(model.observation_space.shape[0])
    max_err = 0.0
    for _ in range(100):
        obs = rng.normal(0.0, 1.0, size=(obs_dim,)).astype(np.float32)
        sb3_act, _ = model.predict(obs, deterministic=True)
        np_act = numpy_forward(weights, obs)
        max_err = max(max_err, float(np.max(np.abs(sb3_act - np_act))))

    if max_err > 1e-5:
        raise RuntimeError(f"Conversion verification failed: max_err={max_err:.6e}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **weights)
    print(f"[policyconv] Exported {model_path.name} -> {out_path}")
    print(f"[policyconv] Layers={layer_idx} ({act_name}), obs_dim={obs_dim}, max_verify_err={max_err:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    convert(args.model, args.out)


if __name__ == "__main__":
    main()
