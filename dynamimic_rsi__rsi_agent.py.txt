"""Conversational Recursive Self-Improvement (RSI) loop with elitist non-regression gating."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from .dynamimic_wm import DifferentiableRewardSandbox, DynaMimicWorldModel
from .mujoco_env import BaseMuJoCoEnv
from .shac_policy import SHACActor, SHACCritic, SHACTrainer


@dataclass
class SkillSpec:
    name: str
    reward_code: str
    eval_steps: int
    horizon: int
    n_iterations: int
    n_updates: int
    contact_bodies: List[str]
    score_fn: Callable[[Dict[str, Any], Dict[str, Any]], float]
    success_fn: Callable[[Dict[str, Any], Dict[str, Any]], bool]
    residual_scale: float = 1.0
    lr_actor: float = 4e-3
    lr_critic: float = 4e-3


@dataclass
class SkillRecord:
    name: str
    verdict: str
    baseline_metrics: Dict[str, Any]
    final_metrics: Dict[str, Any]
    baseline_score: float
    final_score: float
    actor_state_dict: Dict[str, torch.Tensor]
    history: List[Dict[str, Any]] = field(default_factory=list)


class SkillLibrary:
    """In-memory registry of verified skills and their best non-regressed checkpoints."""

    def __init__(self) -> None:
        self._records: Dict[str, SkillRecord] = {}

    def commit(self, record: SkillRecord) -> None:
        self._records[record.name] = record

    def get(self, name: str) -> Optional[SkillRecord]:
        return self._records.get(name)

    def names(self) -> List[str]:
        return list(self._records.keys())

    def __len__(self) -> int:
        return len(self._records)


DEFAULT_SKILLS: Dict[str, SkillSpec] = {
    "arm_push_puck": SkillSpec(
        name="arm_push_puck",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -6.0 * s['puck_goal_dist'] - 1.5 * s['ee_puck_dist'] - 0.02 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=50,
        horizon=12,
        n_iterations=3,
        n_updates=5,
        contact_bodies=["ee", "puck"],
        score_fn=lambda m0, m1: float(m0["puck_goal_dist"] - m1["puck_goal_dist"]),
        success_fn=lambda m0, m1: bool(m1["puck_goal_dist"] < 0.065 or (m0["puck_goal_dist"] - m1["puck_goal_dist"]) > 0.025),
    ),
    "arm_slide_drawer_open": SkillSpec(
        name="arm_slide_drawer_open",
        reward_code=(
            "def compute_reward(s):\n"
            "    return 8.0 * torch.abs(s['drawer_pos']) - 2.0 * s['ee_handle_dist'] - 0.02 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=50,
        horizon=12,
        n_iterations=3,
        n_updates=5,
        contact_bodies=["ee", "drawer"],
        score_fn=lambda m0, m1: float(m1["drawer_progress"]),
        success_fn=lambda m0, m1: bool(m1["drawer_progress"] > 0.03),
    ),
    "humanoid_crouch_to_stand_recovery": SkillSpec(
        name="humanoid_crouch_to_stand_recovery",
        reward_code=(
            "def compute_reward(s):\n"
            "    return 4.0 * s['pelvis_height'] + 2.0 * s['upright_z'] - 0.01 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=60,
        horizon=12,
        n_iterations=3,
        n_updates=5,
        contact_bodies=["l_foot", "r_foot", "pelvis"],
        score_fn=lambda m0, m1: float((m1["pelvis_height"] - m0["pelvis_height"]) + 0.5 * m1["upright_z"]),
        success_fn=lambda m0, m1: bool(m1["pelvis_height"] > 0.63 and m1["upright_z"] > 0.70),
    ),
    "humanoid_walk_and_touch_box": SkillSpec(
        name="humanoid_walk_and_touch_box",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -3.0 * s['dist_to_box'] + 1.5 * s['pelvis_x'] + 2.0 * s['pelvis_height'] + 1.0 * s['upright_z'] - 0.01 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=60,
        horizon=12,
        n_iterations=4,
        n_updates=5,
        contact_bodies=["l_foot", "r_foot", "pelvis"],
        score_fn=lambda m0, m1: float((m1["pelvis_x"] - m0["pelvis_x"]) + 0.25 * m1["upright_z"]),
        success_fn=lambda m0, m1: bool(
            m1["pelvis_height"] > 0.65 and m1["upright_z"] > 0.60 and (m1["pelvis_x"] - m0["pelvis_x"]) > 0.15
        ),
    ),
    "franka_home_reach_target": SkillSpec(
        name="franka_home_reach_target",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -8.0 * s['ee_target_dist'] - 0.005 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=60,
        horizon=10,
        n_iterations=3,
        n_updates=4,
        contact_bodies=[],
        score_fn=lambda m0, m1: float(m0["ee_target_dist"] - m1["ee_target_dist"]),
        success_fn=lambda m0, m1: bool((m0["ee_target_dist"] - m1["ee_target_dist"]) > 0.05 or m1["ee_target_dist"] < 0.20),
    ),
    "g1_stand_balance_and_lean": SkillSpec(
        name="g1_stand_balance_and_lean",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -10.0 * s['hand_target_dist'] + 3.0 * s['pelvis_height'] + 3.0 * s['upright_z'] - 0.01 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=50,
        horizon=8,
        n_iterations=3,
        n_updates=4,
        contact_bodies=["left_ankle_roll_link", "right_ankle_roll_link"],
        score_fn=lambda m0, m1: float((m0["hand_target_dist"] - m1["hand_target_dist"]) + 0.5 * (m1["upright_z"] - 0.95)),
        success_fn=lambda m0, m1: bool(
            m1["pelvis_height"] > 0.72 and m1["upright_z"] > 0.96 and (m0["hand_target_dist"] - m1["hand_target_dist"]) > 0.02
        ),
        residual_scale=0.35,
        lr_actor=1e-3,
        lr_critic=2e-3,
    ),
    "g1_reach_higher_target": SkillSpec(
        name="g1_reach_higher_target",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -10.0 * s['hand_target_dist'] + 3.0 * s['pelvis_height'] + 3.0 * s['upright_z'] - 0.01 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=50,
        horizon=8,
        n_iterations=3,
        n_updates=4,
        contact_bodies=["left_ankle_roll_link", "right_ankle_roll_link"],
        score_fn=lambda m0, m1: float((m0["hand_target_dist"] - m1["hand_target_dist"]) + 0.5 * (m1["upright_z"] - 0.95)),
        success_fn=lambda m0, m1: bool(
            m1["pelvis_height"] > 0.72 and m1["upright_z"] > 0.96 and (m0["hand_target_dist"] - m1["hand_target_dist"]) > 0.02
        ),
        residual_scale=0.35,
        lr_actor=1e-3,
        lr_critic=2e-3,
    ),
}


def rollout_env(
    env: BaseMuJoCoEnv,
    actor: SHACActor,
    steps: int,
    initial_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    record_frames: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Tuple[np.ndarray, np.ndarray]]]:
    if initial_state is not None:
        env.set_state(initial_state[0], initial_state[1])
    else:
        env.reset()
    m0 = env.metrics()
    traj: List[Tuple[np.ndarray, np.ndarray]] = []
    if record_frames:
        traj.append(env.get_state())
    with torch.no_grad():
        for _ in range(steps):
            obs = torch.tensor(env.get_obs(), dtype=torch.float64)
            u = actor(obs.unsqueeze(0)).squeeze(0).numpy()
            env.step(u)
            if record_frames:
                traj.append(env.get_state())
    m1 = env.metrics()
    return m0, m1, traj


class RSIConversationalLoop:
    """Runs SHAC training with elitist non-regression gating against real MuJoCo rollouts."""

    def __init__(
        self,
        env: BaseMuJoCoEnv,
        spec: SkillSpec,
        seed: int = 42,
        lr_actor: float = 4e-3,
        lr_critic: float = 4e-3,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.env = env
        self.spec = spec
        self.wm = DynaMimicWorldModel(
            env.rbm,
            dt=env.dt,
            substeps=2,
            contact_body_names=spec.contact_bodies,
            floor_z=0.0,
        )
        default_ctrl = torch.tensor(env.default_ctrl, dtype=torch.float64)
        self.actor = SHACActor(
            env.obs_dim,
            env.act_dim,
            hidden_dim=64,
            ctrl_low=env.rbm.ctrl_low,
            ctrl_high=env.rbm.ctrl_high,
            default_ctrl=default_ctrl,
            residual_scale=spec.residual_scale,
        )
        self.critic = SHACCritic(env.obs_dim, hidden_dim=64)
        self.trainer = SHACTrainer(
            self.wm,
            self.actor,
            self.critic,
            lr_actor=lr_actor if lr_actor != 4e-3 else spec.lr_actor,
            lr_critic=lr_critic if lr_critic != 4e-3 else spec.lr_critic,
            horizon=spec.horizon,
        )
        self.reward_fn = DifferentiableRewardSandbox(spec.reward_code)

    def run(
        self,
        initial_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> SkillRecord:
        m0_base, m1_base, _ = rollout_env(
            self.env, self.actor, self.spec.eval_steps, initial_state=initial_state
        )
        base_score = self.spec.score_fn(m0_base, m1_base)

        best_score = base_score
        best_metrics = m1_base
        best_state = copy.deepcopy(self.actor.state_dict())
        history: List[Dict[str, Any]] = []

        for it in range(self.spec.n_iterations):
            if initial_state is not None:
                self.env.set_state(initial_state[0], initial_state[1])
            else:
                self.env.reset()
            q0_np, v0_np = self.env.get_state()
            q0 = torch.tensor(q0_np, dtype=torch.float64)
            v0 = torch.tensor(v0_np, dtype=torch.float64)

            stats = self.trainer.train_epoch(
                q0,
                v0,
                self.env.obs_tensor_fn,
                self.env.state_tensor_fn,
                self.reward_fn,
                n_updates=self.spec.n_updates,
            )
            m0_it, m1_it, _ = rollout_env(
                self.env, self.actor, self.spec.eval_steps, initial_state=initial_state
            )
            score_it = self.spec.score_fn(m0_it, m1_it)
            if score_it >= best_score:
                decision = "ACCEPT"
                best_score = score_it
                best_metrics = m1_it
                best_state = copy.deepcopy(self.actor.state_dict())
            else:
                decision = "ROLLBACK"
                self.actor.load_state_dict(best_state)

            history.append(
                {
                    "iter": it,
                    "decision": decision,
                    "score": score_it,
                    "best_score": best_score,
                    **stats,
                }
            )

        self.actor.load_state_dict(best_state)
        verdict = "SUCCESS" if self.spec.success_fn(m0_base, best_metrics) else "IMPROVED" if best_score > base_score else "BASELINE"
        return SkillRecord(
            name=self.spec.name,
            verdict=verdict,
            baseline_metrics=m1_base,
            final_metrics=best_metrics,
            baseline_score=base_score,
            final_score=best_score,
            actor_state_dict=best_state,
            history=history,
        )
