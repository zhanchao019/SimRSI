"""Autonomous room curriculum & continuous multi-stage multi-skill chaining."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .mujoco_env import BaseMuJoCoEnv, make_env
from .rsi_agent import DEFAULT_SKILLS, RSIConversationalLoop, SkillLibrary, SkillRecord, rollout_env
from .shac_policy import SHACActor


@dataclass
class ChainResult:
    domain: str
    skill_sequence: List[str]
    stage_records: List[SkillRecord]
    stage_start_metrics: List[Dict[str, Any]]
    stage_end_metrics: List[Dict[str, Any]]
    continuous_no_reset: bool
    trajectory: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


class AutonomousRoomExplorer:
    """Inspects live room state, proposes skill curriculum, trains & commits to SkillLibrary,
    and executes continuous multi-stage episodes WITHOUT hard resetting between skills.
    """

    def __init__(self, library: Optional[SkillLibrary] = None, seed: int = 42) -> None:
        self.library = library if library is not None else SkillLibrary()
        self.seed = seed

    def propose_curriculum(self, domain: str) -> List[str]:
        if domain == "arm":
            return ["arm_push_puck", "arm_slide_drawer_open"]
        if domain == "humanoid":
            return ["humanoid_crouch_to_stand_recovery", "humanoid_walk_and_touch_box"]
        if domain == "unitree_g1":
            return ["g1_stand_balance_and_lean", "g1_reach_higher_target"]
        raise ValueError(f"Unsupported domain for chaining: {domain}")

    def explore_and_chain(
        self, domain: str, record_trajectory: bool = True
    ) -> ChainResult:
        curriculum = self.propose_curriculum(domain)
        env: BaseMuJoCoEnv = make_env(curriculum[0])
        env.reset()
        current_state: Tuple[np.ndarray, np.ndarray] = env.get_state()

        stage_records: List[SkillRecord] = []
        stage_start_metrics: List[Dict[str, Any]] = []
        stage_end_metrics: List[Dict[str, Any]] = []
        full_traj: List[Tuple[np.ndarray, np.ndarray]] = []

        for idx, skill_name in enumerate(curriculum):
            if hasattr(env, "set_task_target") and skill_name == "g1_reach_higher_target":
                env.set_task_target("reach_higher")
            spec = DEFAULT_SKILLS[skill_name]
            # Train directly from the live terminal state of the previous stage (no hard reset!)
            loop = RSIConversationalLoop(env, spec, seed=self.seed + idx * 17)
            record = loop.run(initial_state=current_state)
            self.library.commit(record)
            stage_records.append(record)

            # Execute committed policy from current_state to capture continuous terminal state
            actor = SHACActor(
                env.obs_dim,
                env.act_dim,
                hidden_dim=64,
                ctrl_low=env.rbm.ctrl_low,
                ctrl_high=env.rbm.ctrl_high,
                default_ctrl=torch.tensor(env.default_ctrl, dtype=torch.float64),
                residual_scale=spec.residual_scale,
            )
            actor.load_state_dict(record.actor_state_dict)
            m0, m1, traj = rollout_env(
                env,
                actor,
                spec.eval_steps,
                initial_state=current_state,
                record_frames=record_trajectory,
            )
            stage_start_metrics.append(m0)
            stage_end_metrics.append(m1)
            if record_trajectory:
                full_traj.extend(traj if idx == 0 else traj[1:])
            # Pass terminal (qpos, qvel) straight into the next stage!
            current_state = env.get_state()

        return ChainResult(
            domain=domain,
            skill_sequence=curriculum,
            stage_records=stage_records,
            stage_start_metrics=stage_start_metrics,
            stage_end_metrics=stage_end_metrics,
            continuous_no_reset=True,
            trajectory=full_traj,
        )
