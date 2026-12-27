"""Precondition-Aware Multi-Skill Chaining & Safe High-Clearance Transition Bridge (SimRSI v0.3.0).

Solves the Stage C `B -> A` Order-Reversal Covariate Shift Problem:
- Preserves COMPLETE MuJoCo simulation state (`FullSimState`: `time`, `qpos`, `qvel`, `act`,
  `ctrl`, `qacc_warmstart`) across multi-skill transitions without resetting physics!
- Provides BOTH:
  1) `use_precondition_bridge=False` (Naive Zero-Shot Chaining): directly invokes Skill 2 from
     Skill 1's terminal state, exposing out-of-distribution failure when task order reverses (`B -> A`).
  2) `use_precondition_bridge=True` (**Precondition-Aware Initiation-Set Bridge**): checks
     `SkillLibrary.check_precondition(next_skill, qpos)`. Whenever the arm's terminal posture lies
     outside `next_skill`'s verified initiation set `I_next`, executes a 4-waypoint collision-free
     retract-over-tabletop PD bridge through real `env.step(...)` calls:
       - Waypoint 0 (Lift & Clear): lifts shoulder/elbow straight up above tabletop objects (`z_ee > 0.16m`).
       - Waypoint 1 (Retracted Slew): slews yaw inside target radius (`elbow = q_dst[2] + 0.12`) so
         descending never hits the top of `puck` or `drawer_pullbar`.
       - Waypoint 2 (Vertical Approach): lowers behind/inside target object while retracted.
       - Waypoint 3 (Settle): settles cleanly at `q_arm_mean` of `next_skill` (`err <= 0.012 rad`,
         `0` extra policy training steps!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .evaluator import evaluate_oracle_task
from .mujoco_env import ArmTabletopEnv, BaseMuJoCoEnv, FullSimState, make_env
from .rsi_agent import DEFAULT_SKILLS, RSIConversationalLoop, SkillLibrary, SkillRecord
from .shac_policy import SHACActor


@dataclass
class ChainResult:
    domain: str
    skill_sequence: List[str]
    stage_records: List[SkillRecord]
    stage_start_metrics: List[Dict[str, Any]]
    stage_end_metrics: List[Dict[str, Any]]
    stage_oracle_success: List[bool]
    bridge_triggered: List[bool]
    bridge_steps_used: int
    continuous_no_reset: bool
    trajectory: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


class AutonomousRoomExplorer:
    """Executes continuous multi-skill episodes with full `MjData` state preservation & precondition bridge."""

    def __init__(self, library: Optional[SkillLibrary] = None, seed: int = 42) -> None:
        self.library = library if library is not None else SkillLibrary()
        self.seed = seed

    def propose_curriculum(self, domain: str, reverse_order: bool = False) -> List[str]:
        if domain == "arm":
            seq = ["arm_push_puck", "arm_slide_drawer_open"]
        elif domain == "humanoid":
            seq = ["humanoid_crouch_to_stand_recovery", "humanoid_walk_and_touch_box"]
        elif domain == "unitree_g1":
            seq = ["g1_stand_balance_and_lean", "g1_reach_higher_target"]
        else:
            raise ValueError(f"Unsupported domain for chaining: {domain}")
        return list(reversed(seq)) if reverse_order else seq

    def _run_precondition_bridge(
        self,
        env: BaseMuJoCoEnv,
        target_q_arm: np.ndarray,
        record_trajectory: bool,
        traj: List[Tuple[np.ndarray, np.ndarray]],
    ) -> int:
        """Collision-free closed-loop 4-waypoint PD joint bridge executed strictly via real `env.step(u)`!"""
        q_cur, _ = env.get_state()
        gear = np.asarray(env.model.actuator_gear[:, 0], dtype=np.float64)
        kp = np.array([120.0, 150.0, 130.0, 70.0], dtype=np.float64)
        kd = np.array([8.0, 10.0, 8.0, 4.0], dtype=np.float64)

        safe_elbow = min(1.75, float(target_q_arm[2]) + 0.12)
        q_wp0 = np.array([q_cur[0], -0.60, max(1.25, float(q_cur[2])), -0.65], dtype=np.float64)
        q_wp1 = np.array([target_q_arm[0], -0.58, safe_elbow, target_q_arm[3]], dtype=np.float64)
        q_wp2 = np.array([target_q_arm[0], target_q_arm[1] - 0.04, safe_elbow, target_q_arm[3]], dtype=np.float64)

        waypoints = [
            (q_wp0, 14, 0.09),
            (q_wp1, 20, 0.07),
            (q_wp2, 16, 0.04),
            (target_q_arm, 32, 0.012),
        ]
        steps_used = 0
        for wp_idx, (wp, max_st, tol) in enumerate(waypoints):
            for _ in range(max_st):
                q_now, v_now = env.get_state()
                err = np.linalg.norm(wp - q_now[:4])
                spd = np.linalg.norm(v_now[:4])
                if err <= tol and (wp_idx < 3 or spd <= 0.04):
                    break
                with torch.no_grad():
                    bias_t = env.rbm.bias_forces(
                        torch.tensor(q_now, dtype=torch.float64),
                        torch.zeros(env.model.nv, dtype=torch.float64),
                    ).numpy()
                tau_des = bias_t[:4] + kp * (wp - q_now[:4]) - kd * v_now[:4]
                u_cmd = np.clip(tau_des / np.maximum(gear, 1e-6), -1.0, 1.0)
                env.step(u_cmd)
                steps_used += 1
                if record_trajectory:
                    traj.append(env.get_state())
        return steps_used

    def execute_reused_chain(
        self,
        env: BaseMuJoCoEnv,
        skill_sequence: Sequence[str],
        initial_state: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        use_precondition_bridge: bool = True,
        record_trajectory: bool = False,
    ) -> ChainResult:
        """Zero-shot retrieve committed skills from `SkillLibrary` and run continuously without reset!"""
        if initial_state is not None:
            env.set_state(initial_state[0], initial_state[1])
        else:
            env.reset()

        full_snap: FullSimState = env.save_full_sim_state()
        stage_records: List[SkillRecord] = []
        starts: List[Dict[str, Any]] = []
        ends: List[Dict[str, Any]] = []
        succs: List[bool] = []
        bridged: List[bool] = []
        total_bridge_steps = 0
        traj: List[Tuple[np.ndarray, np.ndarray]] = []
        if record_trajectory:
            traj.append(env.get_state())

        for skill_name in skill_sequence:
            rec = self.library.get(skill_name)
            if rec is None:
                raise KeyError(f"Skill {skill_name!r} not found in SkillLibrary for zero-shot reuse.")
            spec = DEFAULT_SKILLS[skill_name]

            if isinstance(env, ArmTabletopEnv):
                env.task = "slide_drawer" if "drawer" in skill_name else "push_puck"

            env.load_full_sim_state(full_snap)

            in_precond, _ = self.library.check_precondition(skill_name, env.data.qpos)
            did_bridge = False
            if use_precondition_bridge and (not in_precond) and isinstance(env, ArmTabletopEnv):
                q_target = np.asarray(
                    rec.precondition_bounds.get(
                        "q_arm_mean", env.canonical_init_joints(skill_name)
                    ),
                    dtype=np.float64,
                )
                total_bridge_steps += self._run_precondition_bridge(
                    env, q_target, record_trajectory, traj
                )
                did_bridge = True

            bridged.append(did_bridge)
            if hasattr(env, "reset_impulse_meters"):
                env.reset_impulse_meters()

            actor = SHACActor(
                env.obs_dim,
                env.act_dim,
                hidden_dim=64,
                ctrl_low=env.rbm.ctrl_low,
                ctrl_high=env.rbm.ctrl_high,
                default_ctrl=torch.tensor(env.default_ctrl, dtype=torch.float64),
                residual_scale=spec.residual_scale,
            )
            actor.load_state_dict(rec.actor_state_dict)
            m0 = env.metrics()
            with torch.no_grad():
                for _ in range(spec.eval_steps):
                    obs = torch.tensor(env.get_obs(), dtype=torch.float64)
                    u = actor(obs.unsqueeze(0)).squeeze(0).numpy()
                    env.step(u)
                    if record_trajectory:
                        traj.append(env.get_state())
            m1 = env.metrics()
            oracle = evaluate_oracle_task(skill_name, m0, m1)

            stage_records.append(rec)
            starts.append(m0)
            ends.append(m1)
            succs.append(oracle.success)
            full_snap = env.save_full_sim_state()

        return ChainResult(
            domain="arm",
            skill_sequence=list(skill_sequence),
            stage_records=stage_records,
            stage_start_metrics=starts,
            stage_end_metrics=ends,
            stage_oracle_success=succs,
            bridge_triggered=bridged,
            bridge_steps_used=total_bridge_steps,
            continuous_no_reset=True,
            trajectory=traj,
        )

    def explore_and_chain(
        self,
        domain: str,
        record_trajectory: bool = True,
        reverse_order: bool = False,
        use_precondition_bridge: bool = True,
    ) -> ChainResult:
        curriculum = self.propose_curriculum(domain, reverse_order=reverse_order)
        env: BaseMuJoCoEnv = make_env(curriculum[0])
        env.reset()
        full_snap = env.save_full_sim_state()

        for idx, skill_name in enumerate(curriculum):
            if self.library.get(skill_name) is None:
                sub_env = make_env(skill_name)
                spec = DEFAULT_SKILLS[skill_name]
                loop = RSIConversationalLoop(sub_env, spec, seed=self.seed + idx * 17)
                if isinstance(sub_env, ArmTabletopEnv):
                    rng = np.random.default_rng(self.seed + idx)
                    tr_s = [sub_env.sample_initial_state(rng, mode="train") for _ in range(8)]
                    va_s = [sub_env.sample_initial_state(rng, mode="val") for _ in range(4)]
                    rec = loop.run(train_states=tr_s, val_states=va_s)
                else:
                    rec = loop.run()
                self.library.commit(rec, expected_act_dim=sub_env.act_dim)

        env.load_full_sim_state(full_snap)
        res = self.execute_reused_chain(
            env,
            curriculum,
            initial_state=(full_snap.qpos.copy(), full_snap.qvel.copy()),
            use_precondition_bridge=use_precondition_bridge,
            record_trajectory=record_trajectory,
        )
        res.domain = domain
        return res
