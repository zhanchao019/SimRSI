"""MuJoCo 4.2.0 Environments with Pairwise Impulse Tracking, Low-Friction Icy Tabletop & Full State Snapshots (SimRSI v0.3.0)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import mujoco
import numpy as np
import torch

from .kinematics_crba import DifferentiableRigidBodyModel

MENAGERIE_ROOT = "/tmp/menagerie"

ARM_XML = """
<mujoco model="arm_tabletop_v03">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.005" integrator="implicitfast"/>
  <default>
    <joint damping="3.5" armature="0.05"/>
    <geom condim="3" friction="0.55 0.02 0.005"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" size="2.5 2.5 0.1" pos="0 0 0" friction="0.55 0.02 0.005" rgba="0.82 0.78 0.72 1"/>
    <body name="base" pos="0 0 0.02">
      <geom name="base_geom" type="cylinder" size="0.065 0.02" rgba="0.25 0.28 0.32 1"/>
      <body name="link1" pos="0 0 0.04">
        <joint name="shoulder_yaw" type="hinge" axis="0 0 1" limited="true" range="-2.6 2.6" damping="4.5"/>
        <geom name="l1_geom" type="capsule" fromto="0 0 0.03 0 0 0.14" size="0.032" mass="1.0" rgba="0.3 0.45 0.65 1"/>
        <body name="link2" pos="0 0 0.14">
          <joint name="shoulder_pitch" type="hinge" axis="0 1 0" limited="true" range="-1.8 1.8" damping="5.0"/>
          <geom name="l2_geom" type="capsule" fromto="0 0 0 0.30 0 0" size="0.028" mass="1.0" rgba="0.25 0.55 0.75 1"/>
          <body name="link3" pos="0.30 0 0">
            <joint name="elbow" type="hinge" axis="0 1 0" limited="true" range="-2.2 2.2" damping="5.0"/>
            <geom name="l3_geom" type="capsule" fromto="0 0 0 0.28 0 0" size="0.024" mass="0.8" rgba="0.3 0.65 0.8 1"/>
            <body name="ee" pos="0.28 0 0">
              <joint name="wrist" type="hinge" axis="0 1 0" limited="true" range="-2.0 2.0" damping="3.5"/>
              <geom name="ee_geom" type="sphere" size="0.030" mass="0.35" friction="0.60 0.02 0.005" rgba="0.9 0.4 0.2 1"/>
              <site name="ee_site" pos="0 0 0" size="0.015" rgba="1 0 0 1"/>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="puck" pos="0.44 0.0 0.025">
      <joint name="puck_free" type="free" damping="3.8"/>
      <geom name="puck_geom" type="cylinder" size="0.040 0.025" mass="0.28" friction="0.55 0.02 0.005" rgba="0.15 0.75 0.35 1"/>
    </body>
    <site name="target_site" pos="0.53 0.0 0.025" size="0.050" rgba="0.1 0.9 0.2 0.4"/>

    <body name="drawer_frame" pos="0.52 -0.22 0.05">
      <geom name="drawer_back" type="box" pos="0.07 0 0" size="0.01 0.08 0.045" rgba="0.45 0.35 0.28 1"/>
      <body name="drawer" pos="0 0 0">
        <joint name="drawer_slide" type="slide" axis="-1 0 0" limited="true" range="0.0 0.16" damping="2.2"/>
        <geom name="drawer_box" type="box" size="0.050 0.065 0.038" mass="0.35" rgba="0.72 0.52 0.35 1"/>
        <geom name="drawer_strut_l" type="capsule" fromto="-0.050 -0.055 -0.015 -0.145 -0.055 -0.015" size="0.007" mass="0.03" rgba="0.8 0.8 0.82 1"/>
        <geom name="drawer_strut_r" type="capsule" fromto="-0.050  0.055 -0.015 -0.145  0.055 -0.015" size="0.007" mass="0.03" rgba="0.8 0.8 0.82 1"/>
        <geom name="drawer_pullbar" type="capsule" fromto="-0.145 -0.050 0.010 -0.145  0.050 0.010" size="0.012" mass="0.04" rgba="0.95 0.82 0.22 1"/>
        <site name="drawer_handle" pos="-0.100 0 0.010" size="0.015" rgba="0.95 0.8 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_yaw" joint="shoulder_yaw" gear="42" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="m_pitch" joint="shoulder_pitch" gear="42" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="m_elbow" joint="elbow" gear="36" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="m_wrist" joint="wrist" gear="20" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""

HUMANOID_XML = """
<mujoco model="humanoid_room_v03">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81" timestep="0.005" integrator="implicitfast"/>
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
        <joint name="waist" type="hinge" axis="0 1 0" limited="true" range="-1.2 1.2" damping="2.5"/>
        <geom name="torso_geom" type="capsule" fromto="0 0 0 0 0 0.30" size="0.09" mass="8.0" rgba="0.3 0.5 0.72 1"/>
        <site name="head_site" pos="0 0 0.38" size="0.07" rgba="0.9 0.75 0.6 1"/>
      </body>
      <body name="l_thigh" pos="0 0.10 -0.05">
        <joint name="l_hip" type="hinge" axis="0 1 0" limited="true" range="-1.6 1.6" damping="2.0"/>
        <geom name="l_thigh_g" type="capsule" fromto="0 0 0 0 0 -0.32" size="0.05" mass="3.0" rgba="0.2 0.35 0.55 1"/>
        <body name="l_shin" pos="0 0 -0.32">
          <joint name="l_knee" type="hinge" axis="0 1 0" limited="true" range="-0.1 2.0" damping="2.0"/>
          <geom name="l_shin_g" type="capsule" fromto="0 0 0 0 0 -0.30" size="0.04" mass="2.0" rgba="0.2 0.3 0.48 1"/>
          <body name="l_foot" pos="0.04 0 -0.30">
            <geom name="l_foot_g" type="box" size="0.09 0.05 0.025" mass="0.8" rgba="0.15 0.18 0.22 1"/>
          </body>
        </body>
      </body>
      <body name="r_thigh" pos="0 -0.10 -0.05">
        <joint name="r_hip" type="hinge" axis="0 1 0" limited="true" range="-1.6 1.6" damping="2.0"/>
        <geom name="r_thigh_g" type="capsule" fromto="0 0 0 0 0 -0.32" size="0.05" mass="3.0" rgba="0.2 0.35 0.55 1"/>
        <body name="r_shin" pos="0 0 -0.32">
          <joint name="r_knee" type="hinge" axis="0 1 0" limited="true" range="-0.1 2.0" damping="2.0"/>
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


@dataclass
class FullSimState:
    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    qacc_warmstart: np.ndarray


class BaseMuJoCoEnv:
    def __init__(self, mj_model: mujoco.MjModel, substeps: int = 4) -> None:
        self.model = mj_model
        self.data = mujoco.MjData(mj_model)
        self.substeps = int(substeps)
        self.sub_dt = float(mj_model.opt.timestep)
        self.dt = self.sub_dt * self.substeps
        self.rbm = DifferentiableRigidBodyModel(mj_model, dtype=torch.float64)
        self.default_ctrl = np.zeros(mj_model.nu, dtype=np.float64)
        self.real_env_steps: int = 0

    @property
    def obs_dim(self) -> int:
        return self.model.nq + self.model.nv

    @property
    def act_dim(self) -> int:
        return self.model.nu

    def _compute_gravity_hold_ctrl(self) -> np.ndarray:
        if self.model.nu == 0:
            return np.zeros(0, dtype=np.float64)
        with torch.no_grad():
            bias = self.rbm.bias_forces(
                torch.tensor(self.data.qpos, dtype=torch.float64),
                torch.zeros(self.model.nv, dtype=torch.float64),
            ).numpy()
        out = np.zeros(self.model.nu, dtype=np.float64)
        for i in range(self.model.nu):
            j_id = int(self.model.actuator_trnid[i, 0])
            if 0 <= j_id < self.model.njnt:
                d_adr = int(self.model.jnt_dofadr[j_id])
                gear = float(self.model.actuator_gear[i, 0])
                if abs(gear) > 1e-6 and d_adr < len(bias):
                    val = bias[d_adr] / gear
                    if self.model.actuator_ctrllimited[i]:
                        lo, hi = self.model.actuator_ctrlrange[i]
                        val = np.clip(val, 0.8 * lo, 0.8 * hi)
                    out[i] = val
        return out

    def reset_step_budget_counter(self) -> None:
        self.real_env_steps = 0

    def get_obs(self) -> np.ndarray:
        return np.concatenate([self.data.qpos, self.data.qvel], axis=0).copy()

    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.data.qpos.copy(), self.data.qvel.copy()

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    def save_full_sim_state(self) -> FullSimState:
        return FullSimState(
            time=float(self.data.time),
            qpos=self.data.qpos.copy(),
            qvel=self.data.qvel.copy(),
            act=self.data.act.copy() if self.model.na > 0 else np.zeros(0),
            ctrl=self.data.ctrl.copy(),
            qacc_warmstart=self.data.qacc_warmstart.copy(),
        )

    def load_full_sim_state(self, snap: FullSimState) -> None:
        self.data.time = snap.time
        self.data.qpos[:] = snap.qpos
        self.data.qvel[:] = snap.qvel
        if self.model.na > 0 and len(snap.act) == self.model.na:
            self.data.act[:] = snap.act
        self.data.ctrl[:] = snap.ctrl
        self.data.qacc_warmstart[:] = snap.qacc_warmstart
        mujoco.mj_forward(self.model, self.data)

    def _on_substep_contacts(self) -> None:
        pass

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        u = np.asarray(action, dtype=np.float64).copy()
        for i in range(self.model.nu):
            if self.model.actuator_ctrllimited[i]:
                lo, hi = self.model.actuator_ctrlrange[i]
                u[i] = np.clip(u[i], lo, hi)
        self.data.ctrl[:] = u
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            self._on_substep_contacts()
        self.real_env_steps += 1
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
    """4-DoF Arm + Puck + U-Handle Drawer supporting nominal rubber AND low-friction icy tabletops."""

    def __init__(self, task: str = "push_puck") -> None:
        self.task = task
        xml_str = ARM_XML
        if task == "low_friction_narrow_stop":
            xml_str = (
                ARM_XML.replace('friction="0.55 0.02 0.005"', 'friction="0.04 0.002 0.001"')
                .replace('<joint name="puck_free" type="free" damping="3.8"/>', '<joint name="puck_free" type="free" damping="0.25"/>')
            )
        super().__init__(mujoco.MjModel.from_xml_string(xml_str), substeps=4)
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee")
        self.puck_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "puck")
        self.drawer_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "drawer")
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.target_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "target_site")
        self.drawer_handle_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "drawer_handle")

        puck_jnt = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "puck_free")
        self.drawer_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")
        self.puck_qadr = int(self.model.jnt_qposadr[puck_jnt])
        self.puck_dadr = int(self.model.jnt_dofadr[puck_jnt])
        self.drawer_qadr = int(self.model.jnt_qposadr[self.drawer_jnt_id])
        self.drawer_dadr = int(self.model.jnt_dofadr[self.drawer_jnt_id])

        self._nom_geom_friction = self.model.geom_friction.copy()
        self._nom_body_mass = self.model.body_mass.copy()
        self._nom_dof_damping = self.model.dof_damping.copy()
        self._nom_jnt_range = self.model.jnt_range.copy()

        self.ee_puck_impulse: float = 0.0
        self.ee_drawer_impulse: float = 0.0
        self.last_ee_puck_force = np.zeros(3, dtype=np.float64)
        self.last_ee_drawer_force = np.zeros(3, dtype=np.float64)
        self.reset()
        self.default_ctrl = self._compute_gravity_hold_ctrl()

    def _compute_gravity_hold_ctrl(self) -> np.ndarray:
        q_nom = np.zeros(self.model.nq, dtype=np.float64)
        q_nom[:4] = self.canonical_init_joints()
        q_nom[self.puck_qadr : self.puck_qadr + 7] = np.array([0.44, 0.0, 0.025, 1.0, 0.0, 0.0, 0.0])
        with torch.no_grad():
            bias = self.rbm.bias_forces(
                torch.tensor(q_nom, dtype=torch.float64),
                torch.zeros(self.model.nv, dtype=torch.float64),
            ).numpy()
        gear = np.asarray(self.model.actuator_gear[:, 0], dtype=np.float64)
        return np.clip(bias[:4] / np.maximum(gear, 1e-6), -0.8, 0.8)

    def canonical_init_joints(self, for_task: Optional[str] = None) -> np.ndarray:
        t = for_task or self.task
        if t in ("slide_drawer", "arm_slide_drawer_open"):
            return np.array([-0.478, -0.22, 1.05, -0.83], dtype=np.float64)
        return np.array([0.0, -0.35, 1.62, -1.27], dtype=np.float64)

    def set_domain_perturbation(
        self,
        friction_scale: float = 1.0,
        mass_scale: float = 1.0,
        drawer_locked: bool = False,
    ) -> None:
        self.model.geom_friction[:] = self._nom_geom_friction
        self.model.geom_friction[:, 0] *= float(friction_scale)
        self.model.body_mass[:] = self._nom_body_mass
        self.model.body_mass[self.puck_body_id] *= float(mass_scale)
        self.model.body_mass[self.drawer_body_id] *= float(mass_scale)
        self.model.dof_damping[:] = self._nom_dof_damping
        self.model.jnt_range[:] = self._nom_jnt_range
        if drawer_locked:
            self.model.jnt_range[self.drawer_jnt_id] = np.array([0.0, 0.001])
            self.model.dof_damping[self.drawer_dadr] = 500.0
        mujoco.mj_setConst(self.model, self.data)

    def reset_impulse_meters(self) -> None:
        self.ee_puck_impulse = 0.0
        self.ee_drawer_impulse = 0.0
        self.last_ee_puck_force = np.zeros(3, dtype=np.float64)
        self.last_ee_drawer_force = np.zeros(3, dtype=np.float64)

    def pairwise_force_world(self, body_a: int, body_b: int) -> np.ndarray:
        f_net = np.zeros(3, dtype=np.float64)
        cw = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if (b1 == body_a and b2 == body_b) or (b1 == body_b and b2 == body_a):
                mujoco.mj_contactForce(self.model, self.data, i, cw)
                R_c = np.asarray(con.frame, dtype=np.float64).reshape(3, 3).T
                f_on_b2 = R_c @ cw[:3]
                if b2 == body_b:
                    f_net += f_on_b2
                else:
                    f_net -= f_on_b2
        return f_net

    def _on_substep_contacts(self) -> None:
        f_puck = self.pairwise_force_world(self.ee_body_id, self.puck_body_id)
        f_drw = self.pairwise_force_world(self.ee_body_id, self.drawer_body_id)
        self.ee_puck_impulse += float(np.linalg.norm(f_puck)) * self.sub_dt
        self.ee_drawer_impulse += float(np.linalg.norm(f_drw)) * self.sub_dt
        self.last_ee_puck_force = f_puck
        self.last_ee_drawer_force = f_drw

    def sample_initial_state(
        self,
        rng: np.random.Generator,
        mode: str = "nominal",
    ) -> Tuple[np.ndarray, np.ndarray]:
        q = np.zeros(self.model.nq, dtype=np.float64)
        v = np.zeros(self.model.nv, dtype=np.float64)

        if self.task == "slide_drawer":
            base_arm = self.canonical_init_joints("slide_drawer")
            if mode != "nominal":
                scale = 1.20 if mode == "test" else 1.0
                q[0:4] = base_arm + scale * rng.uniform(
                    [-0.030, -0.025, -0.030, -0.030],
                    [0.030, 0.025, 0.030, 0.030],
                )
            else:
                q[0:4] = base_arm
            puck_xy = np.array([0.44, 0.0], dtype=np.float64) + (
                rng.uniform([-0.012, -0.014], [0.012, 0.014]) if mode != "nominal" else 0.0
            )
            drawer_init = float(rng.uniform(0.0, 0.008)) if mode != "nominal" else 0.0
        else:
            base_arm = self.canonical_init_joints("push_puck")
            if mode != "nominal":
                scale = 1.15 if mode == "test" else 1.0
                q[0:4] = base_arm + scale * rng.uniform(
                    [-0.025, -0.016, -0.022, -0.022],
                    [0.025, 0.016, 0.022, 0.022],
                )
                with torch.no_grad():
                    ee_p = self.rbm.site_pos_world(torch.tensor(q, dtype=torch.float64), self.ee_site_id).numpy()
                puck_x = max(0.432, float(ee_p[0]) + 0.070 + float(rng.uniform(0.0025, 0.0095)))
                puck_y = float(scale * rng.uniform(-0.012, 0.012))
                puck_xy = np.array([puck_x, puck_y], dtype=np.float64)
            else:
                q[0:4] = base_arm
                puck_xy = np.array([0.44, 0.0], dtype=np.float64)
            drawer_init = float(rng.uniform(0.0, 0.13)) if mode != "nominal" else 0.0

        q[self.puck_qadr : self.puck_qadr + 7] = np.array(
            [puck_xy[0], puck_xy[1], 0.025, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        q[self.drawer_qadr] = drawer_init
        return q, v

    def reset(
        self,
        task: Optional[str] = None,
        qpos: Optional[np.ndarray] = None,
        qvel: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if task is not None:
            self.task = task
        mujoco.mj_resetData(self.model, self.data)
        self.reset_impulse_meters()
        if qpos is not None:
            self.data.qpos[:] = qpos
            self.data.qvel[:] = 0.0 if qvel is None else qvel
        else:
            q0, v0 = self.sample_initial_state(np.random.default_rng(0), mode="nominal")
            self.data.qpos[:] = q0
            self.data.qvel[:] = v0
        mujoco.mj_forward(self.model, self.data)
        return self.get_obs()

    def set_state(self, qpos: np.ndarray, qvel: np.ndarray, reset_impulses: bool = True) -> None:
        if reset_impulses:
            self.reset_impulse_meters()
        super().set_state(qpos, qvel)

    def metrics(self) -> Dict[str, Any]:
        ee = self.data.site_xpos[self.ee_site_id].copy()
        target = self.data.site_xpos[self.target_site_id].copy()
        handle = self.data.site_xpos[self.drawer_handle_id].copy()
        puck = self.data.xpos[self.puck_body_id].copy()
        puck_vel = self.data.qvel[self.puck_dadr : self.puck_dadr + 3].copy()
        drawer_open_disp = float(self.data.qpos[self.drawer_qadr])
        drawer_vel = float(self.data.qvel[self.drawer_dadr])
        finite_ok = bool(np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all())
        return {
            "finite_ok": finite_ok,
            "ee_pos": ee,
            "puck_pos": puck,
            "puck_z": float(puck[2]),
            "puck_speed": float(np.linalg.norm(puck_vel[:2])),
            "target_pos": target,
            "puck_goal_dist": float(np.linalg.norm(puck[:2] - target[:2])),
            "ee_puck_dist": float(np.linalg.norm(ee - puck)),
            "ee_handle_dist": float(np.linalg.norm(ee - handle)),
            "drawer_pos": drawer_open_disp,
            "drawer_open_disp": drawer_open_disp,
            "drawer_vel": drawer_vel,
            "drawer_progress": drawer_open_disp,
            "ee_puck_impulse": float(self.ee_puck_impulse),
            "ee_drawer_impulse": float(self.ee_drawer_impulse),
            "last_ee_puck_force": self.last_ee_puck_force.copy(),
            "last_ee_drawer_force": self.last_ee_drawer_force.copy(),
            "ncon": int(self.data.ncon),
        }

    def state_tensor_fn(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        ee_pos = self.rbm.site_pos_world(q, self.ee_site_id)
        target_pos = self.rbm.site_pos_world(q, self.target_site_id)
        handle_pos = self.rbm.site_pos_world(q, self.drawer_handle_id)
        puck_pos = q[self.puck_qadr : self.puck_qadr + 3]
        puck_vxy = v[self.puck_dadr : self.puck_dadr + 2]
        drawer_open_disp = q[self.drawer_qadr]
        return {
            "q": q,
            "v": v,
            "action": action,
            "ee_pos": ee_pos,
            "puck_pos": puck_pos,
            "puck_vxy": puck_vxy,
            "puck_speed": torch.sqrt(torch.sum(puck_vxy * puck_vxy) + 1e-8),
            "target_pos": target_pos,
            "handle_pos": handle_pos,
            "drawer_pos": drawer_open_disp,
            "drawer_open_disp": drawer_open_disp,
            "puck_goal_dist": torch.sqrt(torch.sum((puck_pos[:2] - target_pos[:2]) ** 2) + 1e-8),
            "ee_puck_dist": torch.sqrt(torch.sum((ee_pos - puck_pos) ** 2) + 1e-8),
            "ee_handle_dist": torch.sqrt(torch.sum((ee_pos - handle_pos) ** 2) + 1e-8),
        }


class HumanoidRoomEnv(BaseMuJoCoEnv):
    def __init__(self, task: str = "crouch_to_stand") -> None:
        self.task = task
        super().__init__(mujoco.MjModel.from_xml_string(HUMANOID_XML), substeps=4)
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.box_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "room_box")
        self.box_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "box_site")
        self.box_contact_impulse: float = 0.0
        self.reset()
        self.default_ctrl = self._compute_gravity_hold_ctrl()

    def _on_substep_contacts(self) -> None:
        cw = np.zeros(6, dtype=np.float64)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 == self.box_body_id or b2 == self.box_body_id:
                mujoco.mj_contactForce(self.model, self.data, i, cw)
                self.box_contact_impulse += float(np.linalg.norm(cw[:3])) * self.sub_dt

    def reset(self, task: Optional[str] = None) -> np.ndarray:
        if task is not None:
            self.task = task
        mujoco.mj_resetData(self.model, self.data)
        self.box_contact_impulse = 0.0
        if self.task == "walk_and_touch_box":
            self.data.qpos[0:3] = np.array([-0.28, 0.0, 0.72])
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
            self.data.qpos[7:] = np.array([0.08, -0.15, 0.25, 0.10, 0.20])
        else:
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
        dist_to_box = float(np.linalg.norm(pelvis_pos[:2] - box_pos[:2]))
        return {
            "finite_ok": bool(np.isfinite(self.data.qpos).all()),
            "pelvis_pos": pelvis_pos,
            "pelvis_x": float(pelvis_pos[0]),
            "pelvis_height": float(pelvis_pos[2]),
            "upright_z": upright_z,
            "dist_to_box": dist_to_box,
            "hand_box_dist": dist_to_box,
            "box_contact_impulse": float(self.box_contact_impulse),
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
    def __init__(self, xml_path: str = os.path.join(MENAGERIE_ROOT, "franka_emika_panda", "scene.xml")) -> None:
        m = mujoco.MjModel.from_xml_path(xml_path)
        super().__init__(m, substeps=10)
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
            "finite_ok": bool(np.isfinite(self.data.qpos).all()),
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
    def __init__(
        self,
        task: str = "stand_reach",
        xml_path: str = os.path.join(MENAGERIE_ROOT, "unitree_g1", "scene.xml"),
    ) -> None:
        self.task = task
        m = mujoco.MjModel.from_xml_path(xml_path)
        super().__init__(m, substeps=10)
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
            "finite_ok": bool(np.isfinite(self.data.qpos).all()),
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
    if skill_name == "arm_low_friction_narrow_stop":
        return ArmTabletopEnv(task="low_friction_narrow_stop")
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
