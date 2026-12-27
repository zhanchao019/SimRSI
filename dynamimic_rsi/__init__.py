"""DynaMimic-RSI v0.3.0: Pairwise contact world model, CEG refinement, strict oracle & precondition skill reuse."""

import os as _os
_os.environ.setdefault("OMP_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch as _torch
try:
    _torch.set_num_threads(1)
except Exception:
    pass

from .kinematics_crba import DifferentiableRigidBodyModel
from .pairwise_contact import ContactPairSpec, LearnableContactLaw, PairwiseContactEngine, build_arm_contact_pairs
from .sandbox import SubprocessRewardSandbox, validate_reward_ast
from .evaluator import OracleEvalResult, evaluate_oracle_task
from .dynamimic_wm import DynaMimicWorldModel, DifferentiableRewardSandbox
from .shac_policy import SHACActor, SHACCritic, SHACTrainer
from .mujoco_env import (
    ArmTabletopEnv,
    FullSimState,
    HumanoidRoomEnv,
    MenagerieFrankaEnv,
    MenagerieG1Env,
    make_env,
)
from .rsi_agent import RSIConversationalLoop, SkillLibrary, SkillRecord, SkillSpec
from .skill_chainer import AutonomousRoomExplorer, ChainResult
from .replay_renderer import ReplayRenderer

__version__ = "0.3.0"

__all__ = [
    "DifferentiableRigidBodyModel",
    "ContactPairSpec",
    "LearnableContactLaw",
    "PairwiseContactEngine",
    "build_arm_contact_pairs",
    "SubprocessRewardSandbox",
    "validate_reward_ast",
    "OracleEvalResult",
    "evaluate_oracle_task",
    "DynaMimicWorldModel",
    "DifferentiableRewardSandbox",
    "SHACActor",
    "SHACCritic",
    "SHACTrainer",
    "ArmTabletopEnv",
    "FullSimState",
    "HumanoidRoomEnv",
    "MenagerieFrankaEnv",
    "MenagerieG1Env",
    "make_env",
    "RSIConversationalLoop",
    "SkillLibrary",
    "SkillRecord",
    "SkillSpec",
    "AutonomousRoomExplorer",
    "ChainResult",
    "ReplayRenderer",
]
