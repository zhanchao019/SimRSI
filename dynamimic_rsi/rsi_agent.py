"""Counterexample-Guided Differentiable World-Model Refinement & Precondition-Aware Skill Library (SimRSI v0.3.0).

Upgrades:
1. Full Optimizer & Critic State Rollback (`actor`, `critic`, `opt_actor`, `opt_critic`).
2. Counterexample-Guided World-Model Refinement (`fit_on_counterexamples`): learns pairwise contact
   stiffness/damping/friction AND surface sliding drag delta (`object_drag_delta`), plus adaptive
   braking/approach shaping revision when overshoot (`puck_speed > 0.06`) or low impulse is diagnosed!
3. Empirical Initiation-Set Preconditions (`precondition_bounds`: `q_arm_mean`, `q_arm_radius`)
   recorded automatically when committing a skill to `SkillLibrary`, enabling Stage C's
   `Precondition-Aware Transition Bridge` to detect out-of-distribution handoff postures (e.g. `B -> A`)
   and smoothly slew the arm into the next skill's initiation set without disturbing objects!
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .dynamimic_wm import DifferentiableRewardSandbox, DynaMimicWorldModel
from .evaluator import OracleEvalResult, evaluate_oracle_task
from .mujoco_env import ArmTabletopEnv, BaseMuJoCoEnv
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
    lr_actor: float = 5e-3
    lr_critic: float = 5e-3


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
    version: int = 1
    parent_version: int = 0
    val_constraint_rate: float = 1.0
    val_success_rate: float = 0.0
    reward_code: str = ""
    precondition_bounds: Dict[str, Any] = field(default_factory=dict)


class SkillLibrary:
    """Persistent versioned skill registry with initiation-set preconditions & commit guards."""

    def __init__(self, save_dir: Optional[str] = None) -> None:
        self.save_dir = save_dir
        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)
        self._versions: Dict[str, List[SkillRecord]] = {}

    def commit(
        self,
        record: SkillRecord,
        expected_act_dim: Optional[int] = None,
        require_non_regression: bool = True,
    ) -> Tuple[bool, str]:
        sd = record.actor_state_dict
        required_keys = {"ctrl_low", "ctrl_high", "default_ctrl", "ctrl_half", "net.0.weight"}
        missing = required_keys - set(sd.keys())
        if missing:
            return False, f"REJECTED_CORRUPT_WEIGHTS:{sorted(missing)[0]}"
        for k, tensor in sd.items():
            if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all():
                return False, f"REJECTED_NAN_WEIGHTS:{k}"
        if expected_act_dim is not None and sd["default_ctrl"].numel() != expected_act_dim:
            return False, "REJECTED_ACT_DIM_MISMATCH"

        cand_rank = (
            float(record.val_constraint_rate),
            float(record.val_success_rate),
            float(record.final_score),
        )
        if record.val_constraint_rate < 1.0:
            return False, f"REJECTED_CONSTRAINT_VIOLATION:rate={record.val_constraint_rate:.3f}"

        existing = self._versions.get(record.name, [])
        if existing and require_non_regression:
            inc = existing[-1]
            inc_rank = (
                float(inc.val_constraint_rate),
                float(inc.val_success_rate),
                float(inc.final_score),
            )
            if cand_rank <= inc_rank:
                return (
                    False,
                    f"REJECTED_REGRESSION: cand={cand_rank} <= incumbent_v{inc.version}={inc_rank}",
                )

        new_ver = len(existing) + 1
        parent_ver = existing[-1].version if existing else 0
        committed = copy.deepcopy(record)
        committed.version = new_ver
        committed.parent_version = parent_ver
        self._versions.setdefault(record.name, []).append(committed)

        if self.save_dir:
            pt_path = os.path.join(self.save_dir, f"{record.name}_v{new_ver}.pt")
            torch.save(
                {
                    "name": committed.name,
                    "version": committed.version,
                    "parent_version": committed.parent_version,
                    "verdict": committed.verdict,
                    "val_constraint_rate": committed.val_constraint_rate,
                    "val_success_rate": committed.val_success_rate,
                    "final_score": committed.final_score,
                    "reward_code": committed.reward_code,
                    "precondition_bounds": committed.precondition_bounds,
                    "actor_state_dict": committed.actor_state_dict,
                },
                pt_path,
            )
            manifest_path = os.path.join(self.save_dir, "manifest.json")
            manifest = {
                name: [
                    {
                        "version": r.version,
                        "parent_version": r.parent_version,
                        "verdict": r.verdict,
                        "val_success_rate": r.val_success_rate,
                        "final_score": r.final_score,
                        "precondition_bounds": r.precondition_bounds,
                    }
                    for r in recs
                ]
                for name, recs in self._versions.items()
            }
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)

        return True, f"COMMITTED_v{new_ver}"

    def check_precondition(self, name: str, qpos: np.ndarray) -> Tuple[bool, float]:
        """Check whether current arm joint state `qpos[:4]` lies inside the skill's initiation set."""
        rec = self.get(name)
        if rec is None or not rec.precondition_bounds or "q_arm_mean" not in rec.precondition_bounds:
            return True, 0.0
        q_mean = np.asarray(rec.precondition_bounds["q_arm_mean"], dtype=np.float64)
        radius = float(rec.precondition_bounds.get("q_arm_radius", 0.25))
        dist = float(np.linalg.norm(qpos[: len(q_mean)] - q_mean))
        return (dist <= radius), dist

    def get(self, name: str, version: Optional[int] = None) -> Optional[SkillRecord]:
        recs = self._versions.get(name, [])
        if not recs:
            return None
        if version is None:
            return recs[-1]
        for r in recs:
            if r.version == version:
                return r
        return None

    def versions_of(self, name: str) -> List[SkillRecord]:
        return list(self._versions.get(name, []))

    def names(self) -> List[str]:
        return list(self._versions.keys())

    def __len__(self) -> int:
        return len(self._versions)


def _make_oracle_score_fn(task_name: str) -> Callable[[Dict[str, Any], Dict[str, Any]], float]:
    return lambda m0, m1: evaluate_oracle_task(task_name, m0, m1).oracle_score


def _make_oracle_success_fn(task_name: str) -> Callable[[Dict[str, Any], Dict[str, Any]], bool]:
    return lambda m0, m1: evaluate_oracle_task(task_name, m0, m1).success


DEFAULT_SKILLS: Dict[str, SkillSpec] = {
    "arm_push_puck": SkillSpec(
        name="arm_push_puck",
        reward_code=(
            "def compute_reward(s):\n"
            "    brake = torch.exp(-25.0 * s['puck_goal_dist']**2) * (s['puck_speed']**2)\n"
            "    return -12.0 * s['puck_goal_dist'] - 1.5 * brake\n"
        ),
        eval_steps=35,
        horizon=10,
        n_iterations=4,
        n_updates=4,
        contact_bodies=["ee", "puck"],
        score_fn=_make_oracle_score_fn("arm_push_puck"),
        success_fn=_make_oracle_success_fn("arm_push_puck"),
        residual_scale=0.85,
        lr_actor=3.0e-3,
        lr_critic=4.5e-3,
    ),
    "arm_low_friction_narrow_stop": SkillSpec(
        name="arm_low_friction_narrow_stop",
        reward_code=(
            "def compute_reward(s):\n"
            "    brake = torch.exp(-35.0 * s['puck_goal_dist']**2) * (s['puck_speed']**2) + 0.50 * (s['puck_speed']**2)\n"
            "    return -16.0 * s['puck_goal_dist'] - 9.0 * brake\n"
        ),
        eval_steps=35,
        horizon=10,
        n_iterations=5,
        n_updates=4,
        contact_bodies=["ee", "puck"],
        score_fn=_make_oracle_score_fn("arm_low_friction_narrow_stop"),
        success_fn=_make_oracle_success_fn("arm_low_friction_narrow_stop"),
        residual_scale=0.70,
        lr_actor=6.5e-3,
        lr_critic=5e-3,
    ),
    "arm_slide_drawer_open": SkillSpec(
        name="arm_slide_drawer_open",
        reward_code=(
            "def compute_reward(s):\n"
            "    return 15.0 * s['drawer_open_disp']\n"
        ),
        eval_steps=35,
        horizon=10,
        n_iterations=4,
        n_updates=4,
        contact_bodies=["ee", "drawer"],
        score_fn=_make_oracle_score_fn("arm_slide_drawer_open"),
        success_fn=_make_oracle_success_fn("arm_slide_drawer_open"),
        residual_scale=0.75,
        lr_actor=5e-3,
        lr_critic=5e-3,
    ),
    "humanoid_crouch_to_stand_recovery": SkillSpec(
        name="humanoid_crouch_to_stand_recovery",
        reward_code=(
            "def compute_reward(s):\n"
            "    return 4.0 * s['pelvis_height'] + 2.0 * s['upright_z'] - 0.01 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=50,
        horizon=10,
        n_iterations=3,
        n_updates=4,
        contact_bodies=["l_foot", "r_foot", "pelvis"],
        score_fn=_make_oracle_score_fn("humanoid_crouch_to_stand_recovery"),
        success_fn=_make_oracle_success_fn("humanoid_crouch_to_stand_recovery"),
    ),
    "humanoid_walk_and_touch_box": SkillSpec(
        name="humanoid_walk_and_touch_box",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -3.0 * s['dist_to_box'] + 1.5 * s['pelvis_x'] + 2.0 * s['pelvis_height'] + 1.0 * s['upright_z'] - 0.01 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=55,
        horizon=10,
        n_iterations=3,
        n_updates=4,
        contact_bodies=["l_foot", "r_foot", "pelvis"],
        score_fn=_make_oracle_score_fn("humanoid_walk_and_touch_box"),
        success_fn=_make_oracle_success_fn("humanoid_walk_and_touch_box"),
    ),
    "franka_home_reach_target": SkillSpec(
        name="franka_home_reach_target",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -8.0 * s['ee_target_dist'] - 0.005 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=50,
        horizon=10,
        n_iterations=3,
        n_updates=4,
        contact_bodies=[],
        score_fn=_make_oracle_score_fn("franka_home_reach_target"),
        success_fn=_make_oracle_success_fn("franka_home_reach_target"),
    ),
    "g1_stand_balance_and_lean": SkillSpec(
        name="g1_stand_balance_and_lean",
        reward_code=(
            "def compute_reward(s):\n"
            "    return -10.0 * s['hand_target_dist'] + 3.0 * s['pelvis_height'] + 3.0 * s['upright_z'] - 0.01 * torch.sum(s['action']**2)\n"
        ),
        eval_steps=45,
        horizon=8,
        n_iterations=3,
        n_updates=4,
        contact_bodies=["left_ankle_roll_link", "right_ankle_roll_link"],
        score_fn=_make_oracle_score_fn("g1_stand_balance_and_lean"),
        success_fn=_make_oracle_success_fn("g1_stand_balance_and_lean"),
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
        eval_steps=45,
        horizon=8,
        n_iterations=3,
        n_updates=4,
        contact_bodies=["left_ankle_roll_link", "right_ankle_roll_link"],
        score_fn=_make_oracle_score_fn("g1_reach_higher_target"),
        success_fn=_make_oracle_success_fn("g1_reach_higher_target"),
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
    collect_transitions: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[Any]]:
    if initial_state is not None:
        env.set_state(initial_state[0], initial_state[1])
    else:
        env.reset()
    m0 = env.metrics()
    traj: List[Any] = []
    if record_frames and not collect_transitions:
        traj.append(env.get_state())

    with torch.no_grad():
        for _ in range(steps):
            q_cur, v_cur = env.get_state()
            obs = torch.tensor(env.get_obs(), dtype=torch.float64)
            u = actor(obs.unsqueeze(0)).squeeze(0).numpy()
            _, m_step = env.step(u)
            q_nxt, v_nxt = env.get_state()
            if collect_transitions:
                f_gt = np.zeros(3, dtype=np.float64)
                if isinstance(env, ArmTabletopEnv):
                    f_gt = (
                        m_step["last_ee_drawer_force"]
                        if env.task == "slide_drawer"
                        else m_step["last_ee_puck_force"]
                    )
                traj.append(
                    {
                        "q": torch.tensor(q_cur, dtype=torch.float64),
                        "v": torch.tensor(v_cur, dtype=torch.float64),
                        "u": torch.tensor(u, dtype=torch.float64),
                        "q_next": torch.tensor(q_nxt, dtype=torch.float64),
                        "v_next": torch.tensor(v_nxt, dtype=torch.float64),
                        "f_pair_gt": torch.tensor(f_gt, dtype=torch.float64),
                    }
                )
            elif record_frames:
                traj.append((q_nxt, v_nxt))
    m1 = env.metrics()
    return m0, m1, traj


def evaluate_policy_on_states(
    env: BaseMuJoCoEnv,
    task_name: str,
    actor: SHACActor,
    states: Sequence[Tuple[np.ndarray, np.ndarray]],
    steps: int,
    collect_transitions: bool = False,
) -> Dict[str, Any]:
    evals: List[OracleEvalResult] = []
    all_transitions: List[Dict[str, torch.Tensor]] = []
    last_m1: Dict[str, Any] = {}
    first_m0: Dict[str, Any] = {}
    puck_speeds: List[float] = []
    for idx, st in enumerate(states):
        m0, m1, tr = rollout_env(
            env, actor, steps, initial_state=st, collect_transitions=collect_transitions
        )
        if idx == 0:
            first_m0 = m0
        last_m1 = m1
        puck_speeds.append(float(m1.get("puck_speed", 0.0)))
        evals.append(evaluate_oracle_task(task_name, m0, m1))
        if collect_transitions:
            all_transitions.extend(tr)

    c_rate = float(np.mean([e.constraint_ok for e in evals]))
    s_rate = float(np.mean([e.success for e in evals]))
    mean_score = float(np.mean([e.oracle_score for e in evals]))
    mean_err = float(np.mean([e.target_error for e in evals]))
    mean_imp = float(np.mean([e.contact_impulse for e in evals]))
    return {
        "constraint_rate": c_rate,
        "success_rate": s_rate,
        "mean_score": mean_score,
        "mean_target_error": mean_err,
        "mean_impulse": mean_imp,
        "mean_puck_speed": float(np.mean(puck_speeds)) if puck_speeds else 0.0,
        "rank_key": (int(c_rate == 1.0), s_rate, mean_score),
        "first_m0": first_m0,
        "last_m1": last_m1,
        "transitions": all_transitions,
    }


class RSIConversationalLoop:
    """Counterexample-Guided Differentiable Surrogate + SHAC Refinement with Full Rollback."""

    def __init__(
        self,
        env: BaseMuJoCoEnv,
        spec: SkillSpec,
        seed: int = 42,
        lr_actor: Optional[float] = None,
        lr_critic: Optional[float] = None,
        contact_kp: float = 900.0,
        contact_kd: float = 35.0,
        contact_mu: float = 0.55,
        init_plane_mu: Optional[float] = None,
        init_object_drag_override: Optional[float] = None,
        enable_pairwise_object_contact: bool = True,
        enable_ceg_wm_refinement: bool = True,
        enable_adaptive_reward_revision: bool = True,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.rng = np.random.default_rng(seed)
        self.env = env
        self.spec = copy.deepcopy(spec)
        self.enable_ceg_wm_refinement = bool(enable_ceg_wm_refinement)
        self.enable_adaptive_reward_revision = bool(enable_adaptive_reward_revision)

        self.wm = DynaMimicWorldModel(
            env.rbm,
            dt=env.dt,
            substeps=env.substeps if env.substeps <= 4 else 2,
            contact_body_names=spec.contact_bodies,
            floor_z=0.0,
            contact_kp=contact_kp,
            contact_kd=contact_kd,
            contact_mu=contact_mu,
            init_plane_mu=init_plane_mu,
            init_object_drag_override=init_object_drag_override,
            enable_pairwise_object_contact=enable_pairwise_object_contact,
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
            lr_actor=lr_actor if lr_actor is not None else spec.lr_actor,
            lr_critic=lr_critic if lr_critic is not None else spec.lr_critic,
            horizon=spec.horizon,
        )
        self.active_reward_code = spec.reward_code
        self.reward_fn = DifferentiableRewardSandbox(self.active_reward_code)
        self.counterexample_pool: List[Dict[str, torch.Tensor]] = []
        self._brake_weight = 9.0 if spec.name == "arm_low_friction_narrow_stop" else 1.5

    def _snapshot_training_state(self) -> Dict[str, Any]:
        return {
            "actor": copy.deepcopy(self.actor.state_dict()),
            "critic": copy.deepcopy(self.critic.state_dict()),
            "opt_actor": copy.deepcopy(self.trainer.opt_actor.state_dict()),
            "opt_critic": copy.deepcopy(self.trainer.opt_critic.state_dict()),
            "reward_code": self.active_reward_code,
        }

    def _restore_training_state(self, snap: Dict[str, Any]) -> None:
        self.actor.load_state_dict(snap["actor"])
        self.critic.load_state_dict(snap["critic"])
        self.trainer.opt_actor.load_state_dict(snap["opt_actor"])
        self.trainer.opt_critic.load_state_dict(snap["opt_critic"])
        if snap["reward_code"] != self.active_reward_code:
            self.active_reward_code = snap["reward_code"]
            self.reward_fn = DifferentiableRewardSandbox(self.active_reward_code)

    def _propose_failure_driven_reward_revision(self, val_summary: Dict[str, Any]) -> Optional[str]:
        if not self.enable_adaptive_reward_revision:
            return None
        spd = val_summary.get("mean_puck_speed", 0.0)
        if self.spec.name == "arm_low_friction_narrow_stop":
            if spd > 0.045 or val_summary["mean_target_error"] > 0.035:
                self._brake_weight = min(16.0, self._brake_weight * 1.35)
            return (
                "def compute_reward(s):\n"
                "    brake = torch.exp(-35.0 * s['puck_goal_dist']**2) * (s['puck_speed']**2) + 0.50 * (s['puck_speed']**2)\n"
                f"    return -16.0 * s['puck_goal_dist'] - {self._brake_weight:.3f} * brake\n"
            )
        if self.spec.name == "arm_push_puck":
            if spd > 0.080:
                self._brake_weight = min(4.0, self._brake_weight * 1.30)
                return (
                    "def compute_reward(s):\n"
                    "    brake = torch.exp(-25.0 * s['puck_goal_dist']**2) * (s['puck_speed']**2)\n"
                    f"    return -12.0 * s['puck_goal_dist'] - {self._brake_weight:.3f} * brake\n"
                )
        return None

    def run(
        self,
        initial_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        train_states: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        val_states: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> SkillRecord:
        if val_states is None:
            if initial_state is not None:
                val_states = [initial_state]
            else:
                self.env.reset()
                val_states = [self.env.get_state()]
        if train_states is None:
            train_states = list(val_states)

        arm_qs = np.stack([st[0][: min(4, len(st[0]))] for st in train_states], axis=0)
        q_arm_mean = np.mean(arm_qs, axis=0)
        q_arm_max_dist = float(np.max(np.linalg.norm(arm_qs - q_arm_mean, axis=1)))
        precond = {
            "q_arm_mean": [round(float(x), 5) for x in q_arm_mean],
            "q_arm_radius": round(max(0.18, q_arm_max_dist * 1.5), 5),
        }

        base_eval = evaluate_policy_on_states(
            self.env,
            self.spec.name,
            self.actor,
            val_states,
            self.spec.eval_steps,
            collect_transitions=self.enable_ceg_wm_refinement,
        )
        if self.enable_ceg_wm_refinement:
            self.counterexample_pool.extend(base_eval["transitions"])
            if base_eval["mean_impulse"] < 0.05 and len(val_states) > 0:
                self.env.set_state(val_states[0][0], val_states[0][1])
                is_drw = getattr(self.env, "task", "") == "slide_drawer"
                probe_bias = np.array([0.0, -0.22, 0.25, -0.05]) if is_drw else np.array([0.0, 0.22, -0.22, 0.0])
                for _ in range(min(15, self.spec.eval_steps)):
                    qc, vc = self.env.get_state()
                    u_pr = np.clip(
                        self.env.default_ctrl
                        + probe_bias[: self.env.act_dim]
                        + self.rng.normal(0.0, 0.12, size=self.env.act_dim),
                        -1.0,
                        1.0,
                    )
                    _, ms = self.env.step(u_pr)
                    qn, vn = self.env.get_state()
                    fg = ms["last_ee_drawer_force"] if is_drw else ms["last_ee_puck_force"]
                    self.counterexample_pool.append({
                        "q": torch.tensor(qc, dtype=torch.float64),
                        "v": torch.tensor(vc, dtype=torch.float64),
                        "u": torch.tensor(u_pr, dtype=torch.float64),
                        "q_next": torch.tensor(qn, dtype=torch.float64),
                        "v_next": torch.tensor(vn, dtype=torch.float64),
                        "f_pair_gt": torch.tensor(fg, dtype=torch.float64),
                    })

        best_rank = base_eval["rank_key"]
        best_eval = base_eval
        best_snap = self._snapshot_training_state()
        history: List[Dict[str, Any]] = []
        n_tr = len(train_states)

        for it in range(self.spec.n_iterations):
            wm_fit_stats: Dict[str, float] = {}
            if (
                self.enable_ceg_wm_refinement
                and self.wm.contact_engine.enable_pairwise_object_contact
                and isinstance(self.env, ArmTabletopEnv)
                and len(self.counterexample_pool) >= 6
            ):
                if self.env.task == "slide_drawer":
                    q_idx = [self.env.drawer_qadr]
                    v_idx = [self.env.drawer_dadr]
                    fkey = "ee_drawer_pullbar"
                else:
                    q_idx = [self.env.puck_qadr, self.env.puck_qadr + 1]
                    v_idx = [self.env.puck_dadr, self.env.puck_dadr + 1]
                    fkey = "ee_puck"
                wm_fit_stats = self.wm.fit_on_counterexamples(
                    self.counterexample_pool,
                    object_q_indices=q_idx,
                    object_v_indices=v_idx,
                    pair_force_key=fkey,
                    lr=1.4e-1,
                    n_steps=8,
                    max_batch=8,
                )

            batch_sz = min(2, n_tr)
            idxs = [(it * batch_sz + k) % n_tr for k in range(batch_sz)]
            q0 = torch.stack([torch.tensor(train_states[i][0], dtype=torch.float64) for i in idxs], dim=0)
            v0 = torch.stack([torch.tensor(train_states[i][1], dtype=torch.float64) for i in idxs], dim=0)

            for p in self.wm.parameters():
                p.requires_grad_(False)
            stats = self.trainer.train_epoch(
                q0,
                v0,
                self.env.obs_tensor_fn,
                self.env.state_tensor_fn,
                self.reward_fn,
                n_updates=self.spec.n_updates,
            )
            for p in self.wm.parameters():
                p.requires_grad_(True)

            cand_eval = evaluate_policy_on_states(
                self.env,
                self.spec.name,
                self.actor,
                val_states,
                self.spec.eval_steps,
                collect_transitions=self.enable_ceg_wm_refinement,
            )
            if self.enable_ceg_wm_refinement:
                self.counterexample_pool.extend(cand_eval["transitions"])
                if len(self.counterexample_pool) > 220:
                    self.counterexample_pool = self.counterexample_pool[-220:]

            if cand_eval["rank_key"] >= best_rank:
                decision = "ACCEPT"
                best_rank = cand_eval["rank_key"]
                best_eval = cand_eval
                best_snap = self._snapshot_training_state()
                if self.enable_adaptive_reward_revision and cand_eval["success_rate"] < 0.75:
                    rev = self._propose_failure_driven_reward_revision(cand_eval)
                    if rev is not None:
                        try:
                            self.reward_fn = DifferentiableRewardSandbox(rev)
                            self.active_reward_code = rev
                        except ValueError:
                            pass
            else:
                decision = "ROLLBACK"
                self._restore_training_state(best_snap)
                rev = self._propose_failure_driven_reward_revision(cand_eval)
                if rev is not None:
                    try:
                        self.reward_fn = DifferentiableRewardSandbox(rev)
                        self.active_reward_code = rev
                    except ValueError:
                        pass

            history.append(
                {
                    "iter": it,
                    "decision": decision,
                    "val_success_rate": cand_eval["success_rate"],
                    "score": cand_eval["mean_score"],
                    "best_score": best_eval["mean_score"],
                    "wm_fit": wm_fit_stats,
                    **stats,
                }
            )

        self._restore_training_state(best_snap)
        verdict = (
            "SUCCESS"
            if best_eval["success_rate"] >= 0.5 and best_eval["constraint_rate"] == 1.0
            else "IMPROVED"
            if best_eval["rank_key"] > base_eval["rank_key"]
            else "BASELINE"
        )
        return SkillRecord(
            name=self.spec.name,
            verdict=verdict,
            baseline_metrics=base_eval["last_m1"],
            final_metrics=best_eval["last_m1"],
            baseline_score=base_eval["mean_score"],
            final_score=best_eval["mean_score"],
            actor_state_dict=copy.deepcopy(self.actor.state_dict()),
            history=history,
            val_constraint_rate=best_eval["constraint_rate"],
            val_success_rate=best_eval["success_rate"],
            reward_code=self.active_reward_code,
            precondition_bounds=precond,
        )
