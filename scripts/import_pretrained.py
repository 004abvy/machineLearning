"""Convert pretrained/policy.npz into an SB3 PPO checkpoint (pretrained/ppo_0_steps.zip) for warm-starting & eval."""
import pickle
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from policy import BoundedMeanPolicy

PRETRAINED_DIR = Path(__file__).resolve().parent.parent / "pretrained"


class _DummyEnv(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (105,), np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(105, np.float32), {}

    def step(self, action):
        return np.zeros(105, np.float32), 0.0, False, False, {}


def convert():
    npz_path = PRETRAINED_DIR / "policy.npz"
    w = np.load(npz_path, allow_pickle=False)

    venv = VecNormalize(DummyVecEnv([_DummyEnv]), gamma=0.995)
    venv.obs_rms.mean[:] = w["obs_mean"]
    venv.obs_rms.var[:] = w["obs_var"]
    venv.obs_rms.count = float(w["obs_count"])

    model = PPO(BoundedMeanPolicy, venv, policy_kwargs=dict(net_arch=[256, 256]), device="cpu")
    sd = model.policy.state_dict()
    mapping = {
        "mlp_extractor.policy_net.0.weight": w["pi0_w"].T,
        "mlp_extractor.policy_net.0.bias": w["pi0_b"],
        "mlp_extractor.policy_net.2.weight": w["pi1_w"].T,
        "mlp_extractor.policy_net.2.bias": w["pi1_b"],
        "action_net.0.weight": w["mu_w"].T,
        "action_net.0.bias": w["mu_b"],
        "mlp_extractor.value_net.0.weight": w["vf0_w"].T,
        "mlp_extractor.value_net.0.bias": w["vf0_b"],
        "mlp_extractor.value_net.2.weight": w["vf1_w"].T,
        "mlp_extractor.value_net.2.bias": w["vf1_b"],
        "value_net.weight": w["v_w"].T,
        "value_net.bias": w["v_b"],
        "log_std": w["log_std"],
    }
    for k, arr in mapping.items():
        assert k in sd and sd[k].shape == arr.shape, f"shape mismatch for {k}: {sd[k].shape} vs {arr.shape}"
        sd[k] = torch.tensor(arr, dtype=sd[k].dtype)
    model.policy.load_state_dict(sd)

    zip_path = PRETRAINED_DIR / "ppo_0_steps.zip"
    pkl_path = PRETRAINED_DIR / "ppo_vecnormalize_0_steps.pkl"
    model.save(str(zip_path))
    with open(pkl_path, "wb") as f:
        pickle.dump(venv, f)
    print(f"Saved {zip_path} and {pkl_path}")


if __name__ == "__main__":
    convert()
