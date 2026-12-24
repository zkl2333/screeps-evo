"""M2 在线 PPO Rollout 缓存、无偏 GAE 优势估计与配置数据结构。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    last_values: np.ndarray,
    trunc_values: np.ndarray,
    gamma: float = 0.999,
    gae_lambda: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """计算严格区分 TERMINATED vs TRUNCATED_HORIZON 的 GAE 优势与回报。

    - TERMINATED_STEADY_PASS / TERMINATED_FAKE_RCL3: `next_non_terminal = 0.0`（绝不 bootstrap）
    - TRUNCATED_HORIZON: `next_non_terminal = 1.0`, `next_value = trunc_values[t, b]`（无偏 bootstrap，
      但在递推 `last_gae` 时于 episode 边界严格阻断跨局 GAE 泄漏！）
    """
    t_len, bsz = rewards.shape
    adv = np.zeros((t_len, bsz), dtype=np.float32)
    last_gae = np.zeros((bsz,), dtype=np.float32)
    for t in reversed(range(t_len)):
        is_term = terminated[t].astype(bool)
        is_trunc = truncated[t].astype(bool)
        is_done = is_term | is_trunc
        next_val = last_values if t == t_len - 1 else values[t + 1]
        next_val = np.where(is_trunc, trunc_values[t], next_val)
        non_term = (~is_term).astype(np.float32)
        non_done = (~is_done).astype(np.float32)
        delta = rewards[t] + gamma * next_val * non_term - values[t]
        last_gae = delta + gamma * gae_lambda * non_done * last_gae
        adv[t] = last_gae
    return adv, adv + values


def normalize_advantages(adv: np.ndarray, std_floor: float = 0.2) -> np.ndarray:
    """去均值后除以 max(std, std_floor)，避免把近零残差噪声放大为单位方差假优势。"""
    a = adv.astype(np.float32)
    std = float(a.std())
    return (a - float(a.mean())) / max(std, float(std_floor))


class RolloutBuffer:
    """存储 (T, B, ...) 在线采样轨迹与隐状态起点，供 TBPTT 严格等值重算。"""

    def __init__(self, rollout_len: int, num_envs: int) -> None:
        self.t_len = int(rollout_len)
        self.num_envs = int(num_envs)
        self._steps: list[dict[str, np.ndarray]] = []
        self.rewards = np.zeros((self.t_len, self.num_envs), dtype=np.float32)
        self.values = np.zeros((self.t_len, self.num_envs), dtype=np.float32)
        self.terminated = np.zeros((self.t_len, self.num_envs), dtype=bool)
        self.truncated = np.zeros((self.t_len, self.num_envs), dtype=bool)
        self.trunc_values = np.zeros((self.t_len, self.num_envs), dtype=np.float32)
        self.init_room_h: torch.Tensor | None = None
        self.init_creep_h: torch.Tensor | None = None

    def add(
        self,
        t: int,
        obs_np: dict[str, np.ndarray],
        act_np: dict[str, np.ndarray],
        rec_np: dict[str, np.ndarray],
        reset_mask_np: np.ndarray,
        reward: np.ndarray,
        value: np.ndarray,
        terminated: np.ndarray,
        truncated: np.ndarray,
        trunc_value: np.ndarray,
    ) -> None:
        keep_keys = (
            "spatial", "entities", "entity_mask", "entity_xy", "globals", "prev_slot",
            "my_creep_mask", "mc_mt_mask", "mc_wk_mask", "sp_idx", "sp_valid",
            "sp_op_mask", "sp_dir_mask", "spawn_energy", "tw_idx", "tw_valid",
            "tw_op_mask", "lk_idx", "lk_valid", "lk_mask", "btype_mask", "rm_mask",
        )
        step = {k: obs_np[k] for k in keep_keys}
        step["reset_mask"] = reset_mask_np.astype(bool)
        step.update(act_np)
        step.update(rec_np)
        if t == len(self._steps):
            self._steps.append(step)
        else:
            self._steps[t] = step
        self.rewards[t] = reward
        self.values[t] = value
        self.terminated[t] = terminated
        self.truncated[t] = truncated
        self.trunc_values[t] = trunc_value

    def finalize(
        self,
        last_values: np.ndarray,
        gamma: float = 0.999,
        gae_lambda: float = 0.95,
    ) -> dict[str, np.ndarray]:
        adv, ret = compute_gae(
            self.rewards,
            self.values,
            self.terminated,
            self.truncated,
            last_values,
            self.trunc_values,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        data: dict[str, np.ndarray] = {}
        for k in self._steps[0]:
            arr = np.stack([s[k] for s in self._steps], axis=0)
            data[k] = np.swapaxes(arr, 0, 1)
        data["advantages"] = adv.T
        data["returns"] = ret.T
        data["old_values"] = self.values.T
        return data


@dataclass
class PPOConfig:
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    vf_clip_eps: float = 0.0
    ent_coef: float = 0.01
    kl_bc_coef: float = 0.01
    max_grad_norm: float = 1.0
    gamma: float = 0.999
    gae_lambda: float = 0.95
    chunk_len: int = 32
    update_epochs: int = 4
    target_kl: float = 0.05
    detach_critic_trunk: bool = True
    adv_std_floor: float = 0.3
    amp_bf16: bool = False


@dataclass
class PPOLossStats:
    total_loss: torch.Tensor
    pg_loss: torch.Tensor
    vf_loss: torch.Tensor
    entropy: torch.Tensor
    kl_bc: torch.Tensor
    approx_kl: torch.Tensor
    clip_frac: torch.Tensor
    max_ratio_err: torch.Tensor
    head_logp_diffs: dict[str, float]
    last_room_h: torch.Tensor
    last_creep_h: torch.Tensor
    bc_last_room_h: torch.Tensor | None
    bc_last_creep_h: torch.Tensor | None
    head_ents: torch.Tensor | None = None
    head_ent_active: torch.Tensor | None = None
