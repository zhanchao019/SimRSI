"""DynaMimic-style Differentiable Rigid-Body + Pairwise Contact & Sliding Drag World Model (SimRSI v0.3.0)."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kinematics_crba import DifferentiableRigidBodyModel
from .pairwise_contact import ContactPairSpec, PairwiseContactEngine, build_arm_contact_pairs
from .sandbox import SubprocessRewardSandbox as DifferentiableRewardSandbox

__all__ = ["DifferentiableRewardSandbox", "DynaMimicWorldModel"]


class DynaMimicWorldModel(nn.Module):
    """Differentiable rigid-body + pairwise contact-cone world model with CEG parameter refinement."""

    def __init__(
        self,
        rbm: DifferentiableRigidBodyModel,
        dt: float = 0.02,
        substeps: int = 4,
        contact_body_names: Optional[List[str]] = None,
        contact_pairs: Optional[List[ContactPairSpec]] = None,
        floor_z: float = 0.0,
        contact_kp: float = 900.0,
        contact_kd: float = 35.0,
        contact_mu: float = 0.55,
        init_plane_mu: Optional[float] = None,
        init_object_drag_override: Optional[float] = None,
        object_slide_dofs: Optional[List[int]] = None,
        contact_softness: float = 0.006,
        enable_pairwise_object_contact: bool = True,
        enable_residual_mlp: bool = True,
        joint_limit_kp: float = 120.0,
    ) -> None:
        super().__init__()
        self.rbm = rbm
        self.dt = float(dt)
        self.substeps = int(substeps)
        self.h = self.dt / max(1, self.substeps)
        self.floor_z = float(floor_z)
        self.joint_limit_kp = float(joint_limit_kp)

        if contact_pairs is None and all(
            k in rbm.body_name_to_id for k in ("ee", "puck", "drawer")
        ):
            contact_pairs = build_arm_contact_pairs(rbm)
            if object_slide_dofs is None:
                puck_id = rbm.body_name_to_id["puck"]
                object_slide_dofs = list(rbm.body_dof_indices[puck_id][:2])
        elif contact_pairs is None:
            names = contact_body_names or [
                n for n, bid in rbm.body_name_to_id.items() if rbm.body_mass[bid].item() > 0
            ][-4:]
            contact_pairs = [
                ContactPairSpec(
                    name=f"floor_{n}",
                    kind="body_plane",
                    body_a=0,
                    body_b=rbm.body_name_to_id[n],
                    half_extents_b=(0.0, 0.0, 0.0),
                    plane_z=floor_z,
                )
                for n in names
                if n in rbm.body_name_to_id
            ]

        self.contact_engine = PairwiseContactEngine(
            rbm=rbm,
            pairs=contact_pairs,
            init_kp=contact_kp,
            init_kd=contact_kd,
            init_mu=contact_mu,
            init_plane_mu=init_plane_mu,
            init_object_drag_override=init_object_drag_override,
            object_slide_dofs=object_slide_dofs,
            softness=contact_softness,
            enable_pairwise_object_contact=enable_pairwise_object_contact,
            enable_residual_mlp=enable_residual_mlp,
        )

        j_limited = []
        for j in range(rbm.njnt):
            if bool(rbm.mj_model.jnt_limited[j]) and rbm.jnt_type[j] in (2, 3):
                qadr = rbm.jnt_qposadr[j]
                dadr = rbm.jnt_dofadr[j]
                lo, hi = float(rbm.mj_model.jnt_range[j, 0]), float(rbm.mj_model.jnt_range[j, 1])
                j_limited.append((qadr, dadr, lo, hi))
        self._limited_joints = j_limited

        self.damp_diag = rbm.dof_damping + rbm.dof_kd_servo
        self.kp_diag = (
            rbm.dof_kp_servo + rbm.jnt_stiffness[: rbm.nv]
            if rbm.njnt == rbm.nv
            else rbm.dof_kp_servo
        )

    def smooth_contact_force(
        self, pos_z: torch.Tensor, vel_3: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pen = self.floor_z - pos_z
        n_up = torch.tensor([0.0, 0.0, 1.0], dtype=pos_z.dtype, device=pos_z.device)
        f_w = self.contact_engine.plane_law.compute_force(pen, n_up, -vel_3)
        return f_w, f_w[2]

    def _joint_limit_torques(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        tau_lim = torch.zeros(self.rbm.nv, dtype=q.dtype, device=q.device)
        if not self._limited_joints:
            return tau_lim
        s = 0.005
        for qadr, dadr, lo, hi in self._limited_joints:
            qj, vj = q[qadr], v[dadr]
            pen_lo = s * F.softplus((lo - qj) / s)
            pen_hi = s * F.softplus((qj - hi) / s)
            f_lim = self.joint_limit_kp * (pen_lo - pen_hi) - 4.0 * vj * (
                torch.sigmoid((lo - qj) / s) + torch.sigmoid((qj - hi) / s)
            )
            tau_lim = tau_lim.index_add(0, torch.tensor([dadr], device=q.device), f_lim.unsqueeze(0))
        return tau_lim

    def step_with_info(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        q_cur = q.to(dtype=self.rbm.dtype, device=self.rbm.device)
        v_cur = v.to(dtype=self.rbm.dtype, device=self.rbm.device)
        u_cur = action.to(dtype=self.rbm.dtype, device=self.rbm.device)

        h = self.h
        eye = torch.eye(self.rbm.nv, dtype=self.rbm.dtype, device=self.rbm.device)
        drag_diag = torch.zeros(self.rbm.nv, dtype=self.rbm.dtype, device=self.rbm.device)
        if self.contact_engine.object_slide_dofs:
            d_val = self.contact_engine.object_drag_delta
            for d_i in self.contact_engine.object_slide_dofs:
                drag_diag[d_i] = d_val
        implicit_diag = torch.diag(h * (self.damp_diag + drag_diag) + (h * h) * self.kp_diag + 1e-6)
        last_forces: Dict[str, torch.Tensor] = {}

        for _ in range(self.substeps):
            M = self.rbm.mass_matrix(q_cur)
            bias = self.rbm.bias_forces(q_cur, v_cur)
            tau_act = self.rbm.compute_actuator_torques(q_cur, v_cur, u_cur)
            tau_damp = -self.rbm.dof_damping * v_cur
            tau_c, last_forces = self.contact_engine.compute_generalized_forces(q_cur, v_cur)
            tau_lim = self._joint_limit_torques(q_cur, v_cur)

            H_eff = 0.5 * (M + M.T) + implicit_diag + 1e-6 * eye
            rhs = h * (tau_act + tau_damp + tau_c + tau_lim - bias)
            L = torch.linalg.cholesky(H_eff)
            dv = torch.cholesky_solve(rhs.unsqueeze(-1), L).squeeze(-1)
            v_next = 50.0 * torch.tanh((v_cur + dv) / 50.0)
            q_next = self.rbm.integrate_qpos(q_cur, v_next, h)
            q_cur, v_cur = q_next, v_next

        return q_cur, v_cur, last_forces

    def step(
        self, q: torch.Tensor, v: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_next, v_next, _ = self.step_with_info(q, v, action)
        return q_next, v_next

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
        q, v = q0, v0
        rewards: List[torch.Tensor] = []
        obs_list: List[torch.Tensor] = []
        for _ in range(horizon):
            obs = obs_fn(q, v)
            obs_list.append(obs)
            action = actor(obs.unsqueeze(0)).squeeze(0)
            q, v, forces = self.step_with_info(q, v, action)
            s_dict = state_fn(q, v, action)
            s_dict["contact_forces"] = forces
            rewards.append(reward_fn(s_dict))
        return q, v, rewards, obs_list

    def fit_on_counterexamples(
        self,
        transitions: Sequence[Dict[str, torch.Tensor]],
        object_q_indices: Sequence[int],
        object_v_indices: Sequence[int],
        pair_force_key: Optional[str] = None,
        lr: float = 1.4e-1,
        n_steps: int = 8,
        max_batch: int = 8,
    ) -> Dict[str, float]:
        """Refine pairwise contact & surface sliding drag parameters on mined MuJoCo counterexamples."""
        if not transitions:
            return {"loss_before": 0.0, "loss_after": 0.0}

        q_idx = torch.tensor(list(object_q_indices), dtype=torch.long)
        v_idx = torch.tensor(list(object_v_indices), dtype=torch.long)

        cand = list(transitions[-96:]) if len(transitions) > 96 else list(transitions)
        scored: List[Tuple[float, Dict[str, torch.Tensor]]] = []
        with torch.no_grad():
            for tr in cand:
                obj_disp = float(torch.sum((tr["q_next"][q_idx] - tr["q"][q_idx]) ** 2).item())
                obj_spd = float(torch.sum(tr["v_next"][v_idx] ** 2).item())
                qp, vp, _ = self.step_with_info(tr["q"], tr["v"], tr["u"])
                err = float(
                    torch.sum((qp[q_idx] - tr["q_next"][q_idx]) ** 2).item()
                    + 0.15 * torch.sum((vp[v_idx] - tr["v_next"][v_idx]) ** 2).item()
                )
                priority = err + 0.02 * (obj_disp + 0.05 * obj_spd)
                scored.append((priority, tr))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_batch = [x[1] for x in scored[:max_batch]]

        ce = self.contact_engine
        opt = torch.optim.Adam([
            {"params": [ce.raw_object_drag_delta], "lr": 1.6},
            {"params": [ce.object_law.log_kp, ce.object_law.log_kd, ce.object_law.raw_mu, ce.plane_law.raw_mu], "lr": lr},
            {"params": ce.object_law.res_mlp.parameters(), "lr": 0.015},
        ])
        loss_before, loss_after = 0.0, 0.0

        for step_i in range(n_steps):
            opt.zero_grad()
            total_loss = torch.zeros((), dtype=torch.float64)
            for tr in top_batch:
                qp, vp, f_dict = self.step_with_info(tr["q"], tr["v"], tr["u"])
                l_q = F.mse_loss(qp[q_idx], tr["q_next"][q_idx]) * 600.0
                l_v = F.mse_loss(vp[v_idx], tr["v_next"][v_idx]) * 80.0
                l_f = torch.zeros((), dtype=torch.float64)
                if pair_force_key and "f_pair_gt" in tr and pair_force_key in f_dict:
                    l_f = F.mse_loss(f_dict[pair_force_key] / 30.0, tr["f_pair_gt"] / 30.0) * 0.4
                total_loss = total_loss + l_q + l_v + l_f
            total_loss = total_loss / len(top_batch)
            if step_i == 0:
                loss_before = float(total_loss.detach().item())
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.contact_engine.parameters(), max_norm=5.0)
            opt.step()
            loss_after = float(total_loss.detach().item())

        return {
            "loss_before": loss_before,
            "loss_after": loss_after,
            "kp": float(self.contact_engine.object_law.kp.detach().item()),
            "kd": float(self.contact_engine.object_law.kd.detach().item()),
            "mu": float(self.contact_engine.object_law.mu.detach().item()),
            "plane_mu": float(self.contact_engine.plane_law.mu.detach().item()),
            "drag_delta": float(self.contact_engine.object_drag_delta.detach().item()),
        }
