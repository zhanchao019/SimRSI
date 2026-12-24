"""MuJoCo 4.2.0 environments for custom Arm/Humanoid and real Menagerie Franka Panda & Unitree G1."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch

from .kinematics_crba import DifferentiableRigidBodyModel

MENAGERIE_ROOT = "/tmp/menagerie"

ARM_XML = """
<mujoco model="arm_tabletop">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.005" integrator="RK4"/>
  <default>
    <joint damping="3.5" armature="0.05"/>
    <geom condim="3" friction="0.6 0.05 0.01"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" pos="0 0 0" rgba="0.82 0.78 0.72 1"/>
    <body name="base" pos="0 0 0.02">
      <geom name="base_geom" type="cylinder" size="0.07 0.02" rgba="0.25 0.28 0.32 1"/>
      <body name="link1" pos="0 0 0.04">
        <joint name="shoulder_yaw" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="4.0"/>
        <geom name="l1_geom" type="capsule" fromto="0 0 0.03 0 0 0.14" size="0.035" mass="1.0" rgba="0.3 0.45 0.65 1"/>
        <body name="link2" pos="0 0 0.14">
          <joint name="shoulder_pitch" type="hinge" axis="0 1 0" range="-1.8 1.8" damping="5.0"/>
          <geom name="l2_geom" type="capsule" fromto="0 0 0 0.30 0 0" size="0.03" mass="1.0" rgba="0.25 0.55 0.75 1"/>
          <body name="link3" pos="0.30 0 0">
            <joint name="elbow" type="hinge" axis="0 1 0" range="-2.2 2.2" damping="5.0"/>
            <geom name="l3_geom" type="capsule" fromto="0 0 0 0.28 0 0" size="0.025" mass="0.8" rgba="0.3 0.65 0.8 1"/>
            <body name="ee" pos="0.28 0 0">
              <joint name="wrist" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="3.0"/>
              <geom name="ee_geom" type="sphere" size="0.03" mass="0.35" rgba="0.9 0.4 0.2 1"/>
              <site name="ee_site" pos="0 0 0" size="0.015" rgba="1 0 0 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="puck" pos="0.44 0.0 0.025">
      <joint name="puck_free" type="free" damping="4.5"/>
      <geom name="puck_geom" type="cylinder" size="0.04 0.025" mass="0.25" rgba="0.15 0.75 0.35 1"/>
    </body>
    <site name="target_site" pos="0.54 0.0 0.025" size="0.03" rgba="0.1 0.9 0.2 0.5"/>

    <body name="drawer_frame" pos="0.48 -0.22 0.06">
      <geom name="drawer_back" type="box" pos="0.08 0 0" size="0.01 0.08 0.05" rgba="0.45 0.35 0.28 1"/>
      <body name="drawer" pos="0 0 0">
        <joint name="drawer_slide" type="slide" axis="-1 0 0" range="-0.15 0.15" damping="1.2"/>
        <geom name="drawer_box" type="box" size="0.05 0.065 0.04" mass="0.35" rgba="0.72 0.52 0.35 1"/>
        <site name="drawer_handle" pos="-0.055 0 0" size="0.015" rgba="0.95 0.8 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_yaw" joint="shoulder_yaw" gear="60" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="m_pitch" joint="shoulder_pitch" gear="60" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="m_elbow" joint="elbow" gear="50" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="m_wrist" joint="wrist" gear="25" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""

HUMANOID_XML = """
<mujoco model="humanoid_room">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.005" integrator="RK4"/>
  <default>
    <joint damping="1.5" armature="0.05"/>
    <geom condim="3" friction="0.9 0.05 0.01"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.86 0.86 0.88 1"/>
    <body name="pelvis" pos="0 0 0.72">
      <joint name="root" type="free" damping="0.2"/>
      <geom name="pelvis_geom" type="box" size="0.10 0.12 0.06" mass="6.0" rgba="0.25 0.42 0.65 1"/>
      <body name="torso" pos="0 0 0.10">
        <joint name="waist" type="hinge" axis="0 1 0" range="-1.2 1.2" damping="2.5"/>
        <geom name="torso_geom" type="capsule" fromto="0 0 0 0 0 0.30" size="0.09" mass="8.0" rgba="0.3 0.5 0.72 1"/>
        <site name="head_site" pos="0 0 0.38" size="0.07" rgba="0.9 0.75 0.6 1"/>
      </body>
      <body name="l_thigh" pos="0 0.10 -0.05">
        <joint name="l_hip" type="hinge" axis="0 1 0" range="-1.6 1.6" damping="2.0"/>
        <geom name="l_thigh_g" type="capsule" fromto="0 0 0 0 0 -0.32" size="0.05" mass="3.0" rgba="0.2 0.35 0.55 1"/>
        <body name="l_shin" pos="0 0 -0.32">
          <joint name="l_knee" type="hinge" axis="0 1 0" range="-0.1 2.0" damping="2.0"/>
          <geom name="l_shin_g" type="capsule" fromto="0 0 0 0 0 -0.30" size="0.04" mass="2.0" rgba="0.2 0.3 0.48 1"/>
          <body name="l_foot" pos="0.04 0 -0.30">
            <geom name="l_foot_g" type="box" size="0.09 0.05 0.025" mass="0.8" rgba="0.15 0.18 0.22 1"/>
          </body>
        </body>
      </body>
      <body name="r_thigh" pos="0 -0.10 -0.05">
        <joint name="r_hip" type="hinge" axis="0 1 0" range="-1.6 1.6" damping="2.0"/>
        <geom name="r_thigh_g" type="capsule" fromto="0 0 0 0 0 -0.32" size="0.05" mass="3.0" rgba="0.2 0.35 0.55 1"/>
        <body name="r_shin" pos="0 0 -0.32">
          <joint name="r_knee" type="hinge" axis="0 1 0" range="-0.1 2.0" damping="2.0"/>
          <geom name="r_shin_g" type="capsule" fromto="0 0 0 0 0 -0.30" size="0.04" mass="2.0" rgba="0.2 0.3 0.48 1"/>
          <body name="r_foot" pos="0.04 0 -0.30">
            <geom name="r_foot_g" type="box" size="0.09 0.05 0.025" mass="0.8" rgba="0.15 0.18 0.22 1"/>
          </body>
        </body>
      </body>
    </body>
    <body name="room_box" pos="0.85 0 0.30">
      <geom name="room_box_geom" type="box" size="0.18 0.22 0.30" rgba="0.82 0.48 0.22 1"/>
      <site name="box_site" pos="0 0 0.32" size="0.04" rgba="1 0.8 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="a_waist" joint="waist" gear="80" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="a_l_hip" joint="l_hip" gear="90" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="a_l_knee" joint="l_knee" gear="90" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="a_r_hip" joint="r_hip" gear="90" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="a_r_knee" joint="r_knee" gear="90" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""


class BaseMuJoCoEnv:
    def __init__(self, mj_model: mujoco.MjModel, substeps: int = 4) -> None:
        self.model = mj_model
        self.data = mujoco.MjData(mj_model)
        self.substeps = int(substeps)
        self.dt = float(mj_model.opt.timestep) * self.substeps
        self.rbm = DifferentiableRigidBodyModel(mj_model, dtype=torch.float64)
        self.default_ctrl = np.zeros(mj_model.nu, dtype=np.float64)

    @property
    def obs_dim(self) -> int:
        return self.model.nq + self.model.nv

    @property
    def act_dim(self) -> int:
        return self.model.nu

    def get_obs(self) -> np.ndarray:
        return np.concatenate([self.data.qpos, self.data.qvel], axis=0).copy()

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.data.qpos.copy(), self.data.qvel.copy()

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        u = np.asarray(action, dtype=np.float64)
        for i in range(self.model.nu):
            if self.model.actuator_ctrllimited[i]:
                lo, hi = self.model.actuator_ctrlrange[i]
                u[i] = np.clip(u[i], lo, hi)
        self.data.ctrl[:] = u
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs(), self.metrics()

    def metrics(self) -> Dict[str, Any]:
        raise NotImplementedError

    def obs_tensor_fn(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return torch.cat([q, v], dim=0)

    def state_tensor_fn(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class ArmTabletopEnv(BaseMuJoCoEnv):
    def __init__(self, task: str = "push_puck") -> None:
        self.task = task
        super().__init__(mujoco.MjModel.from_xml_string(ARM_XML), substeps=4)
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.target_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
        self.drawer_handle_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drawer_handle")
        self.puck_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self.drawer_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.puck_qadr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free")])
        self.drawer_qadr = int(self.model.jnt_qposadr[self.drawer_jnt_id])
        self.reset()

    def reset(self, task: Optional[str] = None) -> np.ndarray:
        if task is not None:
            self.task = task
        mujoco.mj_resetData(self.model, self.data)
        if self.task == "slide_drawer":
            # Positioned cleanly in front of drawer handle with zero initial overlap
            self.data.qpos[0:4] = np.array([-0.55, 0.35, 0.55, -0.25])
        else:
            # Positioned cleanly just behind the puck
            self.data.qpos[0:4] = np.array([0.0, 0.55, 0.85, -0.55])
        self.data.qpos[self.puck_qadr : self.puck_qadr + 7] = np.array([0.44, 0.0, 0.025, 1.0, 0.0, 0.0, 0.0])
        self.data.qpos[self.drawer_qadr] = 0.0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def metrics(self) -> Dict[str, Any]:
        ee = self.data.site_xpos[self.ee_site_id].copy()
        target = self.data.site_xpos[self.target_site_id].copy()
        handle = self.data.site_xpos[self.drawer_handle_id].copy()
        puck = self.data.xpos[self.puck_body_id].copy()
        drawer_pos = float(self.data.qpos[self.drawer_qadr])
        return {
            "ee_pos": ee,
            "puck_pos": puck,
            "target_pos": target,
            "puck_goal_dist": float(np.linalg.norm(puck[:2] - target[:2])),
            "ee_puck_dist": float(np.linalg.norm(ee - puck)),
            "ee_handle_dist": float(np.linalg.norm(ee - handle)),
            "drawer_pos": drawer_pos,
            "drawer_progress": abs(drawer_pos),
            "ncon": int(self.data.ncon),
        }

    def state_tensor_fn(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        ee_pos = self.rbm.site_pos_world(q, self.ee_site_id)
        target_pos = self.rbm.site_pos_world(q, self.target_site_id)
        handle_pos = self.rbm.site_pos_world(q, self.drawer_handle_id)
        puck_pos = q[self.puck_qadr : self.puck_qadr + 3]
        drawer_pos = q[self.drawer_qadr]
        return {
            "q": q,
            "v": v,
            "action": action,
            "ee_pos": ee_pos,
            "puck_pos": puck_pos,
            "target_pos": target_pos,
            "handle_pos": handle_pos,
            "drawer_pos": drawer_pos,
            "puck_goal_dist": torch.linalg.norm(puck_pos[:2] - target_pos[:2]),
            "ee_puck_dist": torch.linalg.norm(ee_pos - puck_pos),
            "ee_handle_dist": torch.linalg.norm(ee_pos - handle_pos),
        }


class HumanoidRoomEnv(BaseMuJoCoEnv):
    def __init__(self, task: str = "crouch_to_stand") -> None:
        self.task = task
        super().__init__(mujoco.MjModel.from_xml_string(HUMANOID_XML), substeps=4)
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.box_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "box_site")
        self.reset()

    def reset(self, task: Optional[str] = None) -> np.ndarray:
        if task is not None:
            self.task = task
        mujoco.mj_resetData(self.model, self.data)
        if self.task == "walk_and_touch_box":
            self.data.qpos[0:3] = np.array([-0.28, 0.0, 0.72])
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.data.qpos[7:] = np.array([0.08, -0.15, 0.25, 0.10, 0.20])
        else:
            # Crouched starting posture
            self.data.qpos[0:3] = np.array([0.0, 0.0, 0.56])
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.data.qpos[7:] = np.array([0.25, -0.55, 0.95, -0.55, 0.95])
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def metrics(self) -> Dict[str, Any]:
        pelvis_pos = self.data.xpos[self.pelvis_id].copy()
        pelvis_mat = self.data.xmat[self.pelvis_id].reshape(3, 3)
        upright_z = float(pelvis_mat[2, 2])
        box_pos = self.data.site_xpos[self.box_site_id].copy()
        return {
            "pelvis_pos": pelvis_pos,
            "pelvis_x": float(pelvis_pos[0]),
            "pelvis_height": float(pelvis_pos[2]),
            "upright_z": upright_z,
            "dist_to_box": float(np.linalg.norm(pelvis_pos[:2] - box_pos[:2])),
            "ncon": int(self.data.ncon),
        }

    def state_tensor_fn(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        R_w, p_w, _ = self.rbm.forward_kinematics(q)
        pelvis_pos = p_w[self.pelvis_id]
        upright_z = R_w[self.pelvis_id][2, 2]
        box_pos = self.rbm.site_pos_world(q, self.box_site_id)
        return {
            "q": q,
            "v": v,
            "action": action,
            "pelvis_pos": pelvis_pos,
            "pelvis_x": pelvis_pos[0],
            "pelvis_height": pelvis_pos[2],
            "upright_z": upright_z,
            "dist_to_box": torch.linalg.norm(pelvis_pos[:2] - box_pos[:2]),
        }


class MenagerieFrankaEnv(BaseMuJoCoEnv):
    """Real MuJoCo Menagerie Franka Emika Panda (7-DoF arm + tendon gripper, PD servos)."""

    def __init__(self, xml_path: str = os.path.join(MENAGERIE_ROOT, "franka_emika_panda", "scene.xml")) -> None:
        m = mujoco.MjModel.from_xml_path(xml_path)
        super().__init__(m, substeps=10)  # 10 * 0.002 = 0.02s
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self.target_pos = np.array([0.45, 0.20, 0.42], dtype=np.float64)
        self.reset()

    def reset(self) -> np.ndarray:
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        self.data.qvel[:] = 0.0
        self.default_ctrl = self.data.ctrl.copy()
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def metrics(self) -> Dict[str, Any]:
        ee = self.data.xpos[self.ee_body_id].copy()
        return {
            "ee_pos": ee,
            "target_pos": self.target_pos.copy(),
            "ee_target_dist": float(np.linalg.norm(ee - self.target_pos)),
            "ncon": int(self.data.ncon),
        }

    def state_tensor_fn(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        _, p_w, _ = self.rbm.forward_kinematics(q)
        ee_pos = p_w[self.ee_body_id]
        target = torch.tensor(self.target_pos, dtype=q.dtype, device=q.device)
        return {
            "q": q,
            "v": v,
            "action": action,
            "ee_pos": ee_pos,
            "target_pos": target,
            "ee_target_dist": torch.linalg.norm(ee_pos - target),
        }


class MenagerieG1Env(BaseMuJoCoEnv):
    """Real MuJoCo Menagerie Unitree G1 29-DoF humanoid (PD position servos)."""

    def __init__(
        self,
        task: str = "stand_reach",
        xml_path: str = os.path.join(MENAGERIE_ROOT, "unitree_g1", "scene.xml"),
    ) -> None:
        self.task = task
        m = mujoco.MjModel.from_xml_path(xml_path)
        super().__init__(m, substeps=10)  # 10 * 0.002 = 0.02s
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.l_hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self.r_hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
        self.hand_target_pos = np.array([0.12, 0.0, 0.84], dtype=np.float64)
        self.reset(task=task)

    def set_task_target(self, task: str) -> None:
        self.task = task
        if task == "reach_higher":
            self.hand_target_pos = np.array([0.24, 0.0, 0.96], dtype=np.float64)
        else:
            self.hand_target_pos = np.array([0.12, 0.0, 0.84], dtype=np.float64)

    def reset(self, task: Optional[str] = None) -> np.ndarray:
        if task is not None:
            self.set_task_target(task)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        self.data.qvel[:] = 0.0
        self.default_ctrl = self.data.ctrl.copy()
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def metrics(self) -> Dict[str, Any]:
        pelvis_pos = self.data.xpos[self.pelvis_id].copy()
        pelvis_mat = self.data.xmat[self.pelvis_id].reshape(3, 3)
        upright_z = float(pelvis_mat[2, 2])
        lh = self.data.xpos[self.l_hand_id].copy()
        rh = self.data.xpos[self.r_hand_id].copy()
        hand_mid = 0.5 * (lh + rh)
        return {
            "pelvis_pos": pelvis_pos,
            "pelvis_x": float(pelvis_pos[0]),
            "pelvis_height": float(pelvis_pos[2]),
            "upright_z": upright_z,
            "hand_mid_pos": hand_mid,
            "hand_target_pos": self.hand_target_pos.copy(),
            "hand_target_dist": float(np.linalg.norm(hand_mid - self.hand_target_pos)),
            "ncon": int(self.data.ncon),
        }

    def state_tensor_fn(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        R_w, p_w, _ = self.rbm.forward_kinematics(q)
        pelvis_pos = p_w[self.pelvis_id]
        upright_z = R_w[self.pelvis_id][2, 2]
        hand_mid = 0.5 * (p_w[self.l_hand_id] + p_w[self.r_hand_id])
        target = torch.tensor(self.hand_target_pos, dtype=q.dtype, device=q.device)
        return {
            "q": q,
            "v": v,
            "action": action,
            "pelvis_pos": pelvis_pos,
            "pelvis_x": pelvis_pos[0],
            "pelvis_height": pelvis_pos[2],
            "upright_z": upright_z,
            "hand_mid_pos": hand_mid,
            "hand_target_dist": torch.linalg.norm(hand_mid - target),
        }


def make_env(skill_name: str) -> BaseMuJoCoEnv:
    if skill_name == "arm_push_puck":
        return ArmTabletopEnv(task="push_puck")
    if skill_name == "arm_slide_drawer_open":
        return ArmTabletopEnv(task="slide_drawer")
    if skill_name == "humanoid_crouch_to_stand_recovery":
        return HumanoidRoomEnv(task="crouch_to_stand")
    if skill_name == "humanoid_walk_and_touch_box":
        return HumanoidRoomEnv(task="walk_and_touch_box")
    if skill_name == "franka_home_reach_target":
        return MenagerieFrankaEnv()
    if skill_name == "g1_stand_balance_and_lean":
        return MenagerieG1Env(task="stand_reach")
    if skill_name == "g1_reach_higher_target":
        return MenagerieG1Env(task="reach_higher")
    raise ValueError(f"Unknown skill_name: {skill_name}")
