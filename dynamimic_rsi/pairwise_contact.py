"""Differentiable Geometry-Based Pairwise Action-Reaction Contact & Sliding Drag Module (SimRSI v0.3.0).

Closes Review P0 Gap 3.1 & 3.2 and enables Friction/Drag Counterexample Calibration:
- Computes analytical differentiable signed distances, contact points p_c(q), and normals n(q)
  across independent kinematic trees (`arm_base`, `puck`, `drawer_frame`):
    1) Sphere (`ee`) <-> Cylinder (`puck`)
    2) Sphere (`ee`) <-> Capsule (`drawer_pullbar` & `drawer_front`)
    3) Rigid object (`puck` 4 bottom perimeter points) <-> Table plane (`z = 0`)
- Parameterizes learnable robot-object contact parameters (`kp`, `kd`, `mu`, residual contact-cone
  MLP) AND bounded sigmoid-parameterized learnable object-table sliding drag (`object_drag_delta in [0, 15]`)
  so gradient updates never enter clamp dead zones!
- Projects all pairwise forces onto generalized coordinates with **Newton's 3rd Law**:
      tau_pair = J_{p_c, B}(q)^T F_{A->B} - J_{p_c, A}(q)^T F_{A->B}
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kinematics_crba import DifferentiableRigidBodyModel


@dataclass
class ContactPairSpec:
    name: str
    kind: str  # "sphere_cylinder" | "sphere_capsule" | "body_plane"
    body_a: int  # 0 for static world plane
    body_b: int
    radius_a: float = 0.03
    radius_b: float = 0.04
    half_extents_b: Tuple[float, float, float] = (0.035, 0.035, 0.025)
    offset_a_local: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    seg_b1_local: Tuple[float, float, float] = (-0.145, -0.050, 0.010)
    seg_b2_local: Tuple[float, float, float] = (-0.145, 0.050, 0.010)
    plane_z: float = 0.0


class LearnableContactLaw(nn.Module):
    """Learnable physical contact parameters + residual contact-cone force correction."""

    def __init__(
        self,
        init_kp: float = 900.0,
        init_kd: float = 35.0,
        init_mu: float = 0.55,
        softness: float = 0.006,
        enable_residual_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.softness = float(softness)
        self.log_kp = nn.Parameter(torch.tensor(math.log(max(10.0, init_kp)), dtype=torch.float64))
        self.log_kd = nn.Parameter(torch.tensor(math.log(max(0.5, init_kd)), dtype=torch.float64))
        mu_clamped = min(max(init_mu, 0.01), 1.48)
        self.raw_mu = nn.Parameter(
            torch.tensor(math.log(mu_clamped / (1.5 - mu_clamped)), dtype=torch.float64)
        )
        self.enable_residual_mlp = enable_residual_mlp
        self.res_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.Tanh(),
            nn.Linear(16, 2),
        ).double()
        with torch.no_grad():
            self.res_mlp[-1].weight.zero_()
            self.res_mlp[-1].bias.zero_()

    @property
    def kp(self) -> torch.Tensor:
        return torch.exp(self.log_kp).clamp(min=20.0, max=8000.0)

    @property
    def kd(self) -> torch.Tensor:
        return torch.exp(self.log_kd).clamp(min=0.2, max=400.0)

    @property
    def mu(self) -> torch.Tensor:
        return 1.5 * torch.sigmoid(self.raw_mu)

    def compute_force(
        self,
        penetration: torch.Tensor,
        normal_a2b: torch.Tensor,
        v_rel_a2b: torch.Tensor,
    ) -> torch.Tensor:
        s = self.softness
        depth = s * F.softplus(penetration / s)
        gate = torch.sigmoid(penetration / s)

        vn_approach = torch.dot(v_rel_a2b, normal_a2b)
        v_tan = v_rel_a2b - vn_approach * normal_a2b
        vt_norm = torch.sqrt(torch.sum(v_tan * v_tan) + 1e-10)

        if self.enable_residual_mlp:
            feat = torch.stack(
                [penetration / 0.02, vn_approach.clamp(-3.0, 3.0), vt_norm.clamp(0.0, 3.0), gate]
            )
            res = self.res_mlp(feat)
            fn_scale = 1.0 + 0.35 * torch.tanh(res[0])
            ft_scale = 1.0 + 0.25 * torch.tanh(res[1])
        else:
            fn_scale = torch.tensor(1.0, dtype=penetration.dtype, device=penetration.device)
            ft_scale = torch.tensor(1.0, dtype=penetration.dtype, device=penetration.device)

        raw_fn = fn_scale * (self.kp * depth + self.kd * vn_approach * gate)
        f_n = F.softplus(raw_fn, beta=4.0) * gate
        tan_dir = v_tan / vt_norm
        f_t_mag = self.mu * f_n * torch.tanh((vt_norm / 0.04) * ft_scale)
        return f_n * normal_a2b + f_t_mag * tan_dir


def _inv_bounded_sigmoid(y: float, hi: float = 15.0) -> float:
    p = min(max(y / hi, 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class PairwiseContactEngine(nn.Module):
    """Evaluates geometry-based pairwise contacts, learnable surface drag, and Newton's 3rd Law."""

    def __init__(
        self,
        rbm: DifferentiableRigidBodyModel,
        pairs: List[ContactPairSpec],
        init_kp: float = 900.0,
        init_kd: float = 35.0,
        init_mu: float = 0.55,
        init_plane_mu: Optional[float] = None,
        init_object_drag_override: Optional[float] = None,
        object_slide_dofs: Optional[List[int]] = None,
        softness: float = 0.006,
        enable_pairwise_object_contact: bool = True,
        enable_residual_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.rbm = rbm
        self.pairs = list(pairs)
        self.enable_pairwise_object_contact = bool(enable_pairwise_object_contact)
        self.object_slide_dofs = list(object_slide_dofs or [])

        self.object_law = LearnableContactLaw(
            init_kp=init_kp,
            init_kd=init_kd,
            init_mu=init_mu,
            softness=softness,
            enable_residual_mlp=enable_residual_mlp,
        )
        p_mu = init_mu if init_plane_mu is None else init_plane_mu
        self.plane_law = LearnableContactLaw(
            init_kp=1400.0,
            init_kd=45.0,
            init_mu=p_mu,
            softness=0.003,
            enable_residual_mlp=False,
        )

        # Smooth strictly differentiable sigmoid parameterization in (0, 15.0) — zero clamp deadzone!
        init_drag = 0.01 if init_object_drag_override is None else max(0.01, float(init_object_drag_override))
        self.raw_object_drag_delta = nn.Parameter(
            torch.tensor(_inv_bounded_sigmoid(init_drag, 15.0), dtype=torch.float64)
        )

    @property
    def object_drag_delta(self) -> torch.Tensor:
        return 15.0 * torch.sigmoid(self.raw_object_drag_delta)

    def _sphere_cylinder_geom(
        self,
        p_a: torch.Tensor,
        r_a: float,
        p_b: torch.Tensor,
        R_b: torch.Tensor,
        rad_b: float,
        half_h_b: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rel = R_b.T @ (p_a - p_b)
        xy = rel[:2]
        r_xy = torch.sqrt(torch.sum(xy * xy) + 1e-10)
        clamped_r = torch.minimum(r_xy, torch.tensor(rad_b, dtype=p_a.dtype, device=p_a.device))
        closest_local = torch.stack(
            [xy[0] * (clamped_r / r_xy), xy[1] * (clamped_r / r_xy), rel[2].clamp(-half_h_b, half_h_b)]
        )
        diff_local = rel - closest_local
        dist_out = torch.sqrt(torch.sum(diff_local * diff_local) + 1e-10)
        radial_dir = torch.stack([-xy[0] / r_xy, -xy[1] / r_xy, torch.zeros_like(r_xy)])
        n_local_a2b = torch.where(dist_out > 1e-5, -diff_local / dist_out, radial_dir)
        penetration = r_a - dist_out
        n_world = R_b @ n_local_a2b
        n_world = n_world / torch.sqrt(torch.sum(n_world * n_world) + 1e-12)
        return penetration, n_world, p_b + R_b @ closest_local

    def _sphere_capsule_geom(
        self,
        p_a: torch.Tensor,
        r_a: float,
        p1_b: torch.Tensor,
        p2_b: torch.Tensor,
        r_b: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seg = p2_b - p1_b
        t = (torch.sum((p_a - p1_b) * seg) / (torch.sum(seg * seg) + 1e-12)).clamp(0.0, 1.0)
        closest = p1_b + t * seg
        diff = closest - p_a
        dist = torch.sqrt(torch.sum(diff * diff) + 1e-10)
        n_a2b = diff / dist
        penetration = (r_a + r_b) - dist
        return penetration, n_a2b, p_a + (r_a - 0.5 * penetration) * n_a2b

    def compute_generalized_forces(
        self, q: torch.Tensor, v: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        tau = torch.zeros(self.rbm.nv, dtype=q.dtype, device=q.device)
        R_w, p_w, _ = self.rbm.forward_kinematics(q)
        pair_forces: Dict[str, torch.Tensor] = {}

        if self.object_slide_dofs:
            idx_t = torch.tensor(self.object_slide_dofs, dtype=torch.long, device=q.device)
            drag_f = -self.object_drag_delta * v[idx_t]
            tau = tau.index_add(0, idx_t, drag_f)

        for spec in self.pairs:
            if spec.kind == "body_plane":
                pb, Rb = p_w[spec.body_b], R_w[spec.body_b]
                hx, hy, hz = spec.half_extents_b
                pts = (
                    [
                        torch.tensor([hx, 0.0, -hz], dtype=q.dtype, device=q.device),
                        torch.tensor([-hx, 0.0, -hz], dtype=q.dtype, device=q.device),
                        torch.tensor([0.0, hy, -hz], dtype=q.dtype, device=q.device),
                        torch.tensor([0.0, -hy, -hz], dtype=q.dtype, device=q.device),
                    ]
                    if (hx > 0.0 or hy > 0.0)
                    else [torch.zeros(3, dtype=q.dtype, device=q.device)]
                )
                w_pt = 1.0 / len(pts)
                f_sum = torch.zeros(3, dtype=q.dtype, device=q.device)
                n_up = torch.tensor([0.0, 0.0, 1.0], dtype=q.dtype, device=q.device)
                for lp in pts:
                    pw = pb + Rb @ lp
                    pen = spec.plane_z - pw[2]
                    if float(pen.detach().item()) < -0.06:
                        continue
                    Jp_b, _ = self.rbm.body_jacobian(q, spec.body_b, point_world=pw)
                    f_pt = w_pt * self.plane_law.compute_force(pen, n_up, -(Jp_b @ v))
                    tau = tau + Jp_b.T @ f_pt
                    f_sum = f_sum + f_pt
                pair_forces[spec.name] = f_sum
                continue

            if not self.enable_pairwise_object_contact:
                pair_forces[spec.name] = torch.zeros(3, dtype=q.dtype, device=q.device)
                continue

            pa = p_w[spec.body_a] + R_w[spec.body_a] @ torch.tensor(
                spec.offset_a_local, dtype=q.dtype, device=q.device
            )
            pb, Rb = p_w[spec.body_b], R_w[spec.body_b]

            if spec.kind == "sphere_cylinder":
                pen, n_a2b, p_c = self._sphere_cylinder_geom(
                    pa, spec.radius_a, pb, Rb, spec.radius_b, spec.half_extents_b[2]
                )
            elif spec.kind == "sphere_capsule":
                s1 = pb + Rb @ torch.tensor(spec.seg_b1_local, dtype=q.dtype, device=q.device)
                s2 = pb + Rb @ torch.tensor(spec.seg_b2_local, dtype=q.dtype, device=q.device)
                pen, n_a2b, p_c = self._sphere_capsule_geom(
                    pa, spec.radius_a, s1, s2, spec.radius_b
                )
            else:
                raise ValueError(f"Unknown contact pair kind: {spec.kind}")

            if float(pen.detach().item()) < -0.06:
                pair_forces[spec.name] = torch.zeros(3, dtype=q.dtype, device=q.device)
                continue

            Jp_a, _ = self.rbm.body_jacobian(q, spec.body_a, point_world=p_c)
            Jp_b, _ = self.rbm.body_jacobian(q, spec.body_b, point_world=p_c)
            v_rel_a2b = (Jp_a @ v) - (Jp_b @ v)

            f_a2b = self.object_law.compute_force(pen, n_a2b, v_rel_a2b)
            tau = tau + (Jp_b.T @ f_a2b) - (Jp_a.T @ f_a2b)
            pair_forces[spec.name] = f_a2b

        return tau, pair_forces


def build_arm_contact_pairs(rbm: DifferentiableRigidBodyModel) -> List[ContactPairSpec]:
    ee_id = rbm.body_name_to_id["ee"]
    puck_id = rbm.body_name_to_id["puck"]
    drawer_id = rbm.body_name_to_id["drawer"]
    return [
        ContactPairSpec(
            name="table_puck",
            kind="body_plane",
            body_a=0,
            body_b=puck_id,
            half_extents_b=(0.035, 0.035, 0.025),
            plane_z=0.0,
        ),
        ContactPairSpec(
            name="ee_puck",
            kind="sphere_cylinder",
            body_a=ee_id,
            body_b=puck_id,
            radius_a=0.030,
            radius_b=0.040,
            half_extents_b=(0.040, 0.040, 0.025),
        ),
        ContactPairSpec(
            name="ee_drawer_pullbar",
            kind="sphere_capsule",
            body_a=ee_id,
            body_b=drawer_id,
            radius_a=0.030,
            radius_b=0.012,
            seg_b1_local=(-0.145, -0.050, 0.010),
            seg_b2_local=(-0.145, 0.050, 0.010),
        ),
        ContactPairSpec(
            name="ee_drawer_front",
            kind="sphere_capsule",
            body_a=ee_id,
            body_b=drawer_id,
            radius_a=0.030,
            radius_b=0.014,
            seg_b1_local=(-0.050, -0.050, 0.0),
            seg_b2_local=(-0.050, 0.050, 0.0),
        ),
    ]
