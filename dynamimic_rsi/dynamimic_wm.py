"""DynaMimic-style differentiable rigid-body + contact-cone world model and reward sandbox."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import mujoco
import torch

from .kinematics_crba import DifferentiableRigidBodyModel


class DifferentiableRewardSandbox:
    """Safely compile and execute differentiable PyTorch reward expressions."""

    _ALLOWED_GLOBALS = {
        "__builtins__": {
            "abs": abs,
            "min": min,
            "max": max,
            "float": float,
            "int": int,
            "len": len,
            "sum": sum,
        },
        "torch": torch,
        "math": math,
    }

    def __init__(self, code: str) -> None:
        self.code = code
        self.fn = self._compile(code)

    @classmethod
    def _compile(cls, code: str) -> Callable[[Dict[str, torch.Tensor]], torch.Tensor]:
        forbidden = ("import ", "__", "open(", "exec(", "eval(", "os.", "sys.", "subprocess")
        for tok in forbidden:
            if tok in code:
                raise ValueError(f"Disallowed token in reward sandbox: {tok!r}")
        env: Dict[str, Any] = {}
        exec(compile(code, "<reward_sandbox>", "exec"), dict(cls._ALLOWED_GLOBALS), env)
        if "compute_reward" not in env or not callable(env["compute_reward"]):
            raise ValueError("Reward code must define a callable compute_reward(state).")
        return env["compute_reward"]

    def __call__(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.fn(state)
        if not isinstance(out, torch.Tensor):
            return torch.tensor(float(out), dtype=torch.float64)
        return out


class DynaMimicWorldModel:
    """Two-substep differentiable rigid-body world model with smooth contact cone.

    Supports both direct-torque actuators (custom arm/humanoid) and stiff PD position
    servos (Menagerie Franka Emika Panda kp=4500 & Unitree G1 kp=500) via implicit
    diagonal stiffness/damping stabilization in a single Cholesky solve per substep.
    """

    def __init__(
        self,
        rbm: DifferentiableRigidBodyModel,
        dt: float = 0.02,
        substeps: int = 2,
        contact_body_names: Optional[List[str]] = None,
        floor_z: float = 0.0,
        contact_kp: float = 1200.0,
        contact_kd: float = 60.0,
        contact_mu: float = 0.8,
        contact_softness: float = 0.008,
    ) -> None:
        self.rbm = rbm
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.h = self.dt / max(1, self.substeps)
        self.floor_z = float(floor_z)
        self.contact_kp = float(contact_kp)
        self.contact_kd = float(contact_kd)
        self.contact_mu = float(contact_mu)
        self.contact_softness = float(contact_softness)

        if contact_body_names is None:
            self.contact_body_ids = [
                b for b in range(1, rbm.nbody) if rbm.body_mass[b].item() > 0
            ][-4:]
        else:
            self.contact_body_ids = [
                rbm.body_name_to_id[n] for n in contact_body_names if n in rbm.body_name_to_id
            ]

        # Precompute implicit stabilization diagonal terms (damping + PD servo stiffness/damping).
        self.damp_diag = rbm.dof_damping + rbm.dof_kd_servo
        self.kp_diag = rbm.dof_kp_servo + rbm.jnt_stiffness[: rbm.nv] if rbm.njnt == rbm.nv else rbm.dof_kp_servo

    def smooth_contact_force(
        self, pos_z: torch.Tensor, vel_3: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable softplus normal spring-damper + tanh Coulomb friction cone."""
        pen = self.floor_z - pos_z
        # Smooth penetration depth >= 0
        s = self.contact_softness
        depth = s * torch.nn.functional.softplus(pen / s)
        # Gate damping smoothly with contact activation
        gate = torch.sigmoid(pen / s)
        vn = vel_3[2]
        f_n = torch.relu(self.contact_kp * depth - self.contact_kd * vn * gate)
        # Tangential friction within Coulomb cone |f_t| <= mu * f_n
        vt = vel_3[:2]
        vt_norm = torch.sqrt(torch.sum(vt * vt) + 1e-8)
        f_t_mag = self.contact_mu * f_n * torch.tanh(vt_norm / 0.05)
        f_t = -f_t_mag * (vt / vt_norm)
        f_world = torch.stack([f_t[0], f_t[1], f_n], dim=0)
        return f_world, f_n

    def _contact_generalized_forces(
        self, q: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        tau_c = torch.zeros(self.rbm.nv, dtype=q.dtype, device=q.device)
        if not self.contact_body_ids:
            return tau_c
        _, p_w, _ = self.rbm.forward_kinematics(q)
        for bid in self.contact_body_ids:
            pz = p_w[bid][2]
            if float(pz.detach().item()) > self.floor_z + 0.12:
                continue
            Jp, _ = self.rbm.body_jacobian(q, bid)
            vel = Jp @ v
            f_w, _ = self.smooth_contact_force(pz, vel)
            tau_c = tau_c + Jp.T @ f_w
        return tau_c

    def step(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance state (q, v) by dt using substeps of semi-implicit/implicit Euler."""
        q_cur = q.to(dtype=self.rbm.dtype, device=self.rbm.device)
        v_cur = v.to(dtype=self.rbm.dtype, device=self.rbm.device)
        u_cur = action.to(dtype=self.rbm.dtype, device=self.rbm.device)

        h = self.h
        eye = torch.eye(self.rbm.nv, dtype=self.rbm.dtype, device=self.rbm.device)
        implicit_diag = torch.diag(
            h * self.damp_diag + (h * h) * self.kp_diag + 1e-6
        )

        for _ in range(self.substeps):
            M = self.rbm.mass_matrix(q_cur)
            bias = self.rbm.bias_forces(q_cur, v_cur)
            tau_act = self.rbm.compute_actuator_torques(q_cur, v_cur, u_cur)
            tau_damp = -self.rbm.dof_damping * v_cur
            tau_c = self._contact_generalized_forces(q_cur, v_cur)

            H_eff = 0.5 * (M + M.T) + implicit_diag + 1e-6 * eye
            rhs = h * (tau_act + tau_damp + tau_c - bias)
            L = torch.linalg.cholesky(H_eff)
            dv = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
            v_next = v_cur + dv
            # Gentle velocity bound for gradient stability during early random policies
            v_next = v_next.clamp(min=-25.0, max=25.0)
            q_next = self.rbm.integrate_qpos(q_cur, v_next, h)
            q_cur, v_cur = q_next, v_next

        return q_cur, v_cur

    def rollout_trajectory(
        self,
        q0: torch.Tensor,
        v0: torch.Tensor,
        actor: torch.nn.Module,
        obs_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        state_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]],
        reward_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
        horizon: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Differentiable short-horizon rollout for SHAC / truncated BPTT."""
        q, v = q0, v0
        rewards: List[torch.Tensor] = []
        obs_list: List[torch.Tensor] = []
        for _ in range(horizon):
            obs = obs_fn(q, v)
            obs_list.append(obs)
            action = actor(obs.unsqueeze(0)).squeeze(0)
            q, v = self.step(q, v, action)
            s_dict = state_fn(q, v, action)
            rewards.append(reward_fn(s_dict))
        return q, v, rewards, obs_list
