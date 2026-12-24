"""Exact differentiable kinematics, Jacobians, CRBA, RNEA & actuator model from MuJoCo MjModel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch


def _skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    row0 = torch.stack([z, -vz, vy], dim=-1)
    row1 = torch.stack([vz, z, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, z], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _quat_to_mat(quat: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix."""
    n = torch.linalg.norm(quat, dim=-1, keepdim=True).clamp(min=1e-12)
    q = quat / n
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def _axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula for unit axis (..., 3) and angle (...)."""
    a = axis / torch.linalg.norm(axis, dim=-1, keepdim=True).clamp(min=1e-12)
    c = torch.cos(angle)[..., None, None]
    s = torch.sin(angle)[..., None, None]
    K = _skew(a)
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device).expand_as(K)
    return eye + s * K + (1.0 - c) * (K @ K)


def _spatial_motion_transform(R: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Transform 6D spatial motion [omega; v] from child/local frame to parent/world frame."""
    zero = torch.zeros_like(R)
    top = torch.cat([R, zero], dim=-1)
    bot = torch.cat([_skew(p) @ R, R], dim=-1)
    return torch.cat([top, bot], dim=-2)


def _crm(v: torch.Tensor) -> torch.Tensor:
    """Spatial cross product operator for motion vectors [omega; v]."""
    w = v[..., :3]
    lin = v[..., 3:]
    W = _skew(w)
    V = _skew(lin)
    zero = torch.zeros_like(W)
    return torch.cat(
        [torch.cat([W, zero], dim=-1), torch.cat([V, W], dim=-1)], dim=-2
    )


def _crf(v: torch.Tensor) -> torch.Tensor:
    """Spatial cross product operator for force vectors [tau; f]: -crm(v)^T."""
    return -_crm(v).transpose(-1, -2)


@dataclass
class ActuatorSpec:
    idx: int
    name: str
    trntype: int  # 0=joint, 3=tendon
    trnid0: int
    gaintype: int  # 0=fixed
    biastype: int  # 0=none, 1=affine
    gear: float
    gainprm0: float
    biasprm0: float
    biasprm1: float
    biasprm2: float
    ctrllimited: bool
    ctrl_min: float
    ctrl_max: float
    forcelimited: bool
    force_min: float
    force_max: float
    tendon_qpos_adr: Tuple[int, ...] = ()
    tendon_dof_adr: Tuple[int, ...] = ()
    tendon_coef: Tuple[float, ...] = ()


class DifferentiableRigidBodyModel:
    """Pure-PyTorch differentiable CRBA, RNEA, FK, Jacobians & actuator model from MjModel."""

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        dtype: torch.dtype = torch.float64,
        device: str | torch.device = "cpu",
    ) -> None:
        self.mj_model = mj_model
        self.dtype = dtype
        self.device = torch.device(device)

        self.nbody = int(mj_model.nbody)
        self.njnt = int(mj_model.njnt)
        self.nq = int(mj_model.nq)
        self.nv = int(mj_model.nv)
        self.nu = int(mj_model.nu)

        self.gravity = torch.tensor(mj_model.opt.gravity, dtype=dtype, device=self.device)
        self.body_parent = [int(i) for i in mj_model.body_parentid]
        self.body_pos = torch.tensor(mj_model.body_pos, dtype=dtype, device=self.device)
        self.body_quat = torch.tensor(mj_model.body_quat, dtype=dtype, device=self.device)
        self.body_ipos = torch.tensor(mj_model.body_ipos, dtype=dtype, device=self.device)
        self.body_iquat = torch.tensor(mj_model.body_iquat, dtype=dtype, device=self.device)
        self.body_mass = torch.tensor(mj_model.body_mass, dtype=dtype, device=self.device)
        self.body_inertia = torch.tensor(mj_model.body_inertia, dtype=dtype, device=self.device)

        self.body_jntadr = [int(i) for i in mj_model.body_jntadr]
        self.body_jntnum = [int(i) for i in mj_model.body_jntnum]
        self.jnt_type = [int(i) for i in mj_model.jnt_type]
        self.jnt_qposadr = [int(i) for i in mj_model.jnt_qposadr]
        self.jnt_dofadr = [int(i) for i in mj_model.jnt_dofadr]
        self.jnt_pos = torch.tensor(mj_model.jnt_pos, dtype=dtype, device=self.device)
        self.jnt_axis = torch.tensor(mj_model.jnt_axis, dtype=dtype, device=self.device)
        self.jnt_stiffness = torch.tensor(
            mj_model.jnt_stiffness, dtype=dtype, device=self.device
        )
        self.qpos_spring = torch.tensor(
            mj_model.qpos_spring, dtype=dtype, device=self.device
        )
        self.dof_damping = torch.tensor(mj_model.dof_damping, dtype=dtype, device=self.device)
        self.dof_armature = torch.tensor(mj_model.dof_armature, dtype=dtype, device=self.device)
        self.dof_frictionloss = torch.tensor(
            mj_model.dof_frictionloss, dtype=dtype, device=self.device
        )

        # Precompute spatial inertias I_i in each body's local frame (origin = body frame origin).
        self.body_I_spatial: List[torch.Tensor] = []
        for b in range(self.nbody):
            m = self.body_mass[b]
            R_i = _quat_to_mat(self.body_iquat[b])
            I_diag = torch.diag(self.body_inertia[b])
            I_c = R_i @ I_diag @ R_i.T
            c = self.body_ipos[b]
            C = _skew(c)
            # Parallel axis theorem to body origin: I_o = I_c + m * C * C^T
            I_o = I_c + m * (C @ C.T)
            eye3 = torch.eye(3, dtype=dtype, device=self.device)
            top = torch.cat([I_o, m * C], dim=-1)
            bot = torch.cat([-m * C, m * eye3], dim=-1)
            self.body_I_spatial.append(torch.cat([top, bot], dim=-2))

        # Body name maps
        self.body_name_to_id: Dict[str, int] = {}
        for b in range(self.nbody):
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b)
            if name:
                self.body_name_to_id[name] = b
        self.site_name_to_id: Dict[str, int] = {}
        for s in range(int(mj_model.nsite)):
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_SITE, s)
            if name:
                self.site_name_to_id[name] = s
        self.site_bodyid = [int(i) for i in mj_model.site_bodyid]
        self.site_pos = torch.tensor(mj_model.site_pos, dtype=dtype, device=self.device)

        # Joint-level DOF indices for each body
        self.body_dof_indices: List[List[int]] = [[] for _ in range(self.nbody)]
        for b in range(self.nbody):
            adr = self.body_jntadr[b]
            for j in range(adr, adr + self.body_jntnum[b]):
                jt = self.jnt_type[j]
                dadr = self.jnt_dofadr[j]
                if jt == int(mujoco.mjtJoint.mjJNT_FREE):
                    self.body_dof_indices[b].extend(range(dadr, dadr + 6))
                elif jt == int(mujoco.mjtJoint.mjJNT_BALL):
                    self.body_dof_indices[b].extend(range(dadr, dadr + 3))
                else:
                    self.body_dof_indices[b].append(dadr)

        # Parse actuators (supports joint + fixed tendon, fixed gain, none/affine bias)
        self.actuators: List[ActuatorSpec] = []
        self.dof_kp_servo = torch.zeros(self.nv, dtype=dtype, device=self.device)
        self.dof_kd_servo = torch.zeros(self.nv, dtype=dtype, device=self.device)
        for i in range(self.nu):
            name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}"
            trntype = int(mj_model.actuator_trntype[i])
            trnid0 = int(mj_model.actuator_trnid[i, 0])
            gaintype = int(mj_model.actuator_gaintype[i])
            biastype = int(mj_model.actuator_biastype[i])
            gear = float(mj_model.actuator_gear[i, 0])
            gainprm0 = float(mj_model.actuator_gainprm[i, 0])
            b0 = float(mj_model.actuator_biasprm[i, 0])
            b1 = float(mj_model.actuator_biasprm[i, 1])
            b2 = float(mj_model.actuator_biasprm[i, 2])
            clim = bool(mj_model.actuator_ctrllimited[i])
            cmin, cmax = float(mj_model.actuator_ctrlrange[i, 0]), float(mj_model.actuator_ctrlrange[i, 1])
            flim = bool(mj_model.actuator_forcelimited[i])
            fmin, fmax = float(mj_model.actuator_forcerange[i, 0]), float(mj_model.actuator_forcerange[i, 1])

            t_qadr: Tuple[int, ...] = ()
            t_dadr: Tuple[int, ...] = ()
            t_coef: Tuple[float, ...] = ()
            if trntype == int(mujoco.mjtTrn.mjTRN_TENDON):
                adr = int(mj_model.tendon_adr[trnid0])
                num = int(mj_model.tendon_num[trnid0])
                qadrs, dadrs, coefs = [], [], []
                for w in range(adr, adr + num):
                    j = int(mj_model.wrap_objid[w])
                    coef = float(mj_model.wrap_prm[w])
                    qadrs.append(self.jnt_qposadr[j])
                    dadrs.append(self.jnt_dofadr[j])
                    coefs.append(coef)
                t_qadr, t_dadr, t_coef = tuple(qadrs), tuple(dadrs), tuple(coefs)
                if biastype == int(mujoco.mjtBias.mjBIAS_AFFINE):
                    for dadr, coef in zip(t_dadr, t_coef):
                        self.dof_kp_servo[dadr] += max(0.0, -b1 * gear * coef * coef)
                        self.dof_kd_servo[dadr] += max(0.0, -b2 * gear * coef * coef)
            elif trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
                dadr = self.jnt_dofadr[trnid0]
                if biastype == int(mujoco.mjtBias.mjBIAS_AFFINE):
                    self.dof_kp_servo[dadr] += max(0.0, -b1 * gear)
                    self.dof_kd_servo[dadr] += max(0.0, -b2 * gear)

            self.actuators.append(
                ActuatorSpec(
                    idx=i,
                    name=name,
                    trntype=trntype,
                    trnid0=trnid0,
                    gaintype=gaintype,
                    biastype=biastype,
                    gear=gear,
                    gainprm0=gainprm0,
                    biasprm0=b0,
                    biasprm1=b1,
                    biasprm2=b2,
                    ctrllimited=clim,
                    ctrl_min=cmin,
                    ctrl_max=cmax,
                    forcelimited=flim,
                    force_min=fmin,
                    force_max=fmax,
                    tendon_qpos_adr=t_qadr,
                    tendon_dof_adr=t_dadr,
                    tendon_coef=t_coef,
                )
            )

        self.ctrl_low = torch.tensor(
            [a.ctrl_min if a.ctrllimited else -1.0 for a in self.actuators],
            dtype=dtype,
            device=self.device,
        )
        self.ctrl_high = torch.tensor(
            [a.ctrl_max if a.ctrllimited else 1.0 for a in self.actuators],
            dtype=dtype,
            device=self.device,
        )

    def _joint_motion_and_subspace(
        self, b: int, q: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Return (R_parent_to_body, p_parent_to_body, list of 6D S columns in body frame)."""
        R = _quat_to_mat(self.body_quat[b])
        p = self.body_pos[b]
        adr = self.body_jntadr[b]
        num = self.body_jntnum[b]
        if num == 0:
            return R, p, []

        dtype, device = q.dtype, q.device
        eye3 = torch.eye(3, dtype=dtype, device=device)
        z3 = torch.zeros(3, dtype=dtype, device=device)

        # Handle free joint (single root joint)
        if num == 1 and self.jnt_type[adr] == int(mujoco.mjtJoint.mjJNT_FREE):
            qadr = self.jnt_qposadr[adr]
            pos = q[qadr : qadr + 3]
            quat = q[qadr + 3 : qadr + 7]
            R_w = _quat_to_mat(quat)
            # In MuJoCo, free-joint v = [v_world (3); omega_local (3)]
            S_cols: List[torch.Tensor] = []
            for k in range(3):
                # World linear unit axis expressed in body frame
                v_local = R_w.T @ eye3[:, k]
                S_cols.append(torch.cat([z3, v_local], dim=0))
            for k in range(3):
                S_cols.append(torch.cat([eye3[:, k], z3], dim=0))
            return R_w, pos, S_cols

        # General serial chain of hinge/slide joints on this body
        # Track accumulated rotation/position relative to parent body frame.
        S_cols_info: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        R_acc = R
        p_acc = p
        for j in range(adr, adr + num):
            jt = self.jnt_type[j]
            qadr = self.jnt_qposadr[j]
            axis_b = self.jnt_axis[j] / torch.linalg.norm(self.jnt_axis[j]).clamp(min=1e-12)
            anchor_b = self.jnt_pos[j]
            if jt == int(mujoco.mjtJoint.mjJNT_HINGE):
                theta = q[qadr]
                R_j = _axis_angle_to_mat(axis_b, theta)
                p_j = anchor_b - R_j @ anchor_b
                p_acc = p_acc + R_acc @ p_j
                R_acc = R_acc @ R_j
                # Record axis and anchor in the frame AFTER this joint (same body frame after subsequent joints)
                S_cols_info.append((R_acc.clone(), p_acc + R_acc @ anchor_b, 0))
            elif jt == int(mujoco.mjtJoint.mjJNT_SLIDE):
                d = q[qadr]
                p_acc = p_acc + R_acc @ (axis_b * d)
                S_cols_info.append((R_acc.clone(), p_acc + R_acc @ anchor_b, 1))
            else:
                raise NotImplementedError(f"Unsupported joint type {jt} on body {b}")

        # Express each joint's motion subspace in the final body frame (R_acc, p_acc).
        S_cols = []
        for idx, j in enumerate(range(adr, adr + num)):
            jt = self.jnt_type[j]
            axis_b = self.jnt_axis[j] / torch.linalg.norm(self.jnt_axis[j]).clamp(min=1e-12)
            R_j_frame, anchor_in_parent, _ = S_cols_info[idx]
            axis_in_parent = R_j_frame @ axis_b
            axis_in_body = R_acc.T @ axis_in_parent
            if jt == int(mujoco.mjtJoint.mjJNT_HINGE):
                r_in_body = R_acc.T @ (anchor_in_parent - p_acc)
                v_lin = torch.linalg.cross(axis_in_body, -r_in_body)
                S_cols.append(torch.cat([axis_in_body, v_lin], dim=0))
            else:
                S_cols.append(torch.cat([z3, axis_in_body], dim=0))

        return R_acc, p_acc, S_cols

    def forward_kinematics(
        self, q: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """Return world (R_w[b], p_w[b], S_local_cols[b]) for every body b."""
        q = q.to(dtype=self.dtype, device=self.device)
        eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        z3 = torch.zeros(3, dtype=self.dtype, device=self.device)
        R_w: List[torch.Tensor] = [eye3] * self.nbody
        p_w: List[torch.Tensor] = [z3] * self.nbody
        S_local: List[List[torch.Tensor]] = [[] for _ in range(self.nbody)]

        for b in range(1, self.nbody):
            par = self.body_parent[b]
            R_rel, p_rel, S_cols = self._joint_motion_and_subspace(b, q)
            R_w[b] = R_w[par] @ R_rel
            p_w[b] = p_w[par] + R_w[par] @ p_rel
            S_local[b] = S_cols
        return R_w, p_w, S_local

    def body_jacobian(
        self,
        q: torch.Tensor,
        body_id: int,
        point_world: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (Jp, Jr) each shape (3, nv) matching mujoco.mj_jacBody / mj_jac."""
        R_w, p_w, S_local = self.forward_kinematics(q)
        target_p = p_w[body_id] if point_world is None else point_world.to(
            dtype=self.dtype, device=self.device
        )

        # Collect ancestor chain from body_id up to root (excluding world body 0).
        chain = set()
        cur = body_id
        while cur > 0:
            chain.add(cur)
            cur = self.body_parent[cur]

        Jp_cols = [torch.zeros(3, dtype=self.dtype, device=self.device) for _ in range(self.nv)]
        Jr_cols = [torch.zeros(3, dtype=self.dtype, device=self.device) for _ in range(self.nv)]

        for b in chain:
            dofs = self.body_dof_indices[b]
            Rb = R_w[b]
            pb = p_w[b]
            r = target_p - pb
            for dadr, s_col in zip(dofs, S_local[b]):
                w_w = Rb @ s_col[:3]
                v_w = Rb @ s_col[3:]
                Jr_cols[dadr] = w_w
                Jp_cols[dadr] = v_w + torch.linalg.cross(w_w, r)

        return torch.stack(Jp_cols, dim=1), torch.stack(Jr_cols, dim=1)

    def site_pos_world(self, q: torch.Tensor, site_id: int) -> torch.Tensor:
        R_w, p_w, _ = self.forward_kinematics(q)
        b = self.site_bodyid[site_id]
        return p_w[b] + R_w[b] @ self.site_pos[site_id]

    def site_jacobian(self, q: torch.Tensor, site_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        b = self.site_bodyid[site_id]
        p_site = self.site_pos_world(q, site_id)
        return self.body_jacobian(q, b, point_world=p_site)

    def mass_matrix(self, q: torch.Tensor) -> torch.Tensor:
        """Exact Composite Rigid Body Algorithm (CRBA) matching mujoco.mj_fullM."""
        q = q.to(dtype=self.dtype, device=self.device)
        R_rel_list: List[torch.Tensor] = [torch.eye(3, dtype=self.dtype, device=self.device)] * self.nbody
        p_rel_list: List[torch.Tensor] = [torch.zeros(3, dtype=self.dtype, device=self.device)] * self.nbody
        S_list: List[List[torch.Tensor]] = [[] for _ in range(self.nbody)]

        for b in range(1, self.nbody):
            R_rel, p_rel, S_cols = self._joint_motion_and_subspace(b, q)
            R_rel_list[b] = R_rel
            p_rel_list[b] = p_rel
            S_list[b] = S_cols

        # Composite spatial inertias initialized to individual body inertias.
        Ic = [I.clone() for I in self.body_I_spatial]
        X_up: List[Optional[torch.Tensor]] = [None] * self.nbody
        for b in range(1, self.nbody):
            X_up[b] = _spatial_motion_transform(R_rel_list[b], p_rel_list[b])

        for b in range(self.nbody - 1, 0, -1):
            par = self.body_parent[b]
            if par > 0:
                Xb = X_up[b]
                assert Xb is not None
                # Transform force-space inertia from child to parent: X_inv^T I X_inv
                R = R_rel_list[b]
                p = p_rel_list[b]
                zero = torch.zeros_like(R)
                # Motion transform child -> parent is X_b; parent -> child is X_inv
                X_p2c = torch.cat(
                    [
                        torch.cat([R.T, zero], dim=-1),
                        torch.cat([-R.T @ _skew(p), R.T], dim=-1),
                    ],
                    dim=-2,
                )
                Ic[par] = Ic[par] + X_p2c.T @ Ic[b] @ X_p2c

        M = torch.zeros((self.nv, self.nv), dtype=self.dtype, device=self.device)
        for b in range(1, self.nbody):
            dofs_b = self.body_dof_indices[b]
            if not dofs_b:
                continue
            S_b = torch.stack(S_list[b], dim=1)  # (6, ndof_b)
            F_b = Ic[b] @ S_b  # (6, ndof_b)
            M_bb = S_b.T @ F_b
            idx_b = torch.tensor(dofs_b, dtype=torch.long, device=self.device)
            M[idx_b[:, None], idx_b[None, :]] = M[idx_b[:, None], idx_b[None, :]] + M_bb

            # Propagate spatial forces up to ancestors
            j = b
            F_cur = F_b
            while self.body_parent[j] > 0:
                R = R_rel_list[j]
                p = p_rel_list[j]
                zero = torch.zeros_like(R)
                X_p2c = torch.cat(
                    [
                        torch.cat([R.T, zero], dim=-1),
                        torch.cat([-R.T @ _skew(p), R.T], dim=-1),
                    ],
                    dim=-2,
                )
                F_cur = X_p2c.T @ F_cur
                j = self.body_parent[j]
                dofs_j = self.body_dof_indices[j]
                if dofs_j:
                    S_j = torch.stack(S_list[j], dim=1)
                    M_jb = S_j.T @ F_cur
                    idx_j = torch.tensor(dofs_j, dtype=torch.long, device=self.device)
                    M[idx_j[:, None], idx_b[None, :]] = M[idx_j[:, None], idx_b[None, :]] + M_jb
                    M[idx_b[:, None], idx_j[None, :]] = M[idx_b[:, None], idx_j[None, :]] + M_jb.T

        # Add joint armature on diagonal (matches MuJoCo mj_fullM)
        M = M + torch.diag(self.dof_armature)
        return 0.5 * (M + M.T)

    def bias_forces(self, q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Exact Recursive Newton-Euler Algorithm (RNEA) matching data.qfrc_bias."""
        q = q.to(dtype=self.dtype, device=self.device)
        v = v.to(dtype=self.dtype, device=self.device)

        eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        z3 = torch.zeros(3, dtype=self.dtype, device=self.device)
        z6 = torch.zeros(6, dtype=self.dtype, device=self.device)

        R_rel_list = [eye3] * self.nbody
        p_rel_list = [z3] * self.nbody
        S_list: List[List[torch.Tensor]] = [[] for _ in range(self.nbody)]
        v_body = [z6] * self.nbody
        a_body = [z6] * self.nbody
        a_body[0] = torch.cat([z3, -self.gravity], dim=0)
        f_body = [z6] * self.nbody

        for b in range(1, self.nbody):
            par = self.body_parent[b]
            R_rel, p_rel, S_cols = self._joint_motion_and_subspace(b, q)
            R_rel_list[b] = R_rel
            p_rel_list[b] = p_rel
            S_list[b] = S_cols

            zero = torch.zeros_like(R_rel)
            X_p2c = torch.cat(
                [
                    torch.cat([R_rel.T, zero], dim=-1),
                    torch.cat([-R_rel.T @ _skew(p_rel), R_rel.T], dim=-1),
                ],
                dim=-2,
            )
            dofs = self.body_dof_indices[b]
            if dofs:
                S_b = torch.stack(S_cols, dim=1)
                v_j = S_b @ v[torch.tensor(dofs, dtype=torch.long, device=self.device)]
            else:
                v_j = z6

            v_b = X_p2c @ v_body[par] + v_j
            adr_b = self.body_jntadr[b]
            is_free = (
                self.body_jntnum[b] == 1
                and self.jnt_type[adr_b] == int(mujoco.mjtJoint.mjJNT_FREE)
            )
            if is_free:
                # For MuJoCo free joints v_lin is expressed in world frame, so the spatial
                # acceleration in body frame carries -[0; omega x v_lin] to cancel crf's m*(omega x v_lin).
                w_local = v_b[:3]
                v_local = v_b[3:]
                c_free = torch.cat([z3, -torch.linalg.cross(w_local, v_local)], dim=0)
                a_b = X_p2c @ a_body[par] + c_free
            else:
                a_b = X_p2c @ a_body[par] + _crm(v_b) @ v_j
            v_body[b] = v_b
            a_body[b] = a_b
            I_b = self.body_I_spatial[b]
            f_body[b] = I_b @ a_b + _crf(v_b) @ (I_b @ v_b)

        tau_cols = [torch.zeros((), dtype=self.dtype, device=self.device) for _ in range(self.nv)]
        for b in range(self.nbody - 1, 0, -1):
            dofs = self.body_dof_indices[b]
            if dofs:
                S_b = torch.stack(S_list[b], dim=1)
                tau_b = S_b.T @ f_body[b]
                for k, dadr in enumerate(dofs):
                    tau_cols[dadr] = tau_b[k]
            par = self.body_parent[b]
            if par > 0:
                R_rel = R_rel_list[b]
                p_rel = p_rel_list[b]
                zero = torch.zeros_like(R_rel)
                X_p2c = torch.cat(
                    [
                        torch.cat([R_rel.T, zero], dim=-1),
                        torch.cat([-R_rel.T @ _skew(p_rel), R_rel.T], dim=-1),
                    ],
                    dim=-2,
                )
                f_body[par] = f_body[par] + X_p2c.T @ f_body[b]

        return torch.stack(tau_cols, dim=0)

    def compute_actuator_torques(
        self, q: torch.Tensor, v: torch.Tensor, ctrl: torch.Tensor
    ) -> torch.Tensor:
        """Exact differentiable MuJoCo actuator transmission + gain/bias + force clipping.

        Matches data.qfrc_actuator for joint & fixed-tendon actuators with fixed gain
        and none/affine bias (covers arm, humanoid, Franka Emika Panda, and Unitree G1).
        """
        q = q.to(dtype=self.dtype, device=self.device)
        v = v.to(dtype=self.dtype, device=self.device)
        ctrl = ctrl.to(dtype=self.dtype, device=self.device)
        if self.nu == 0:
            return torch.zeros(self.nv, dtype=self.dtype, device=self.device)

        qfrc = torch.zeros(self.nv, dtype=self.dtype, device=self.device)
        for a in self.actuators:
            u = ctrl[a.idx]
            if a.ctrllimited:
                u = u.clamp(min=a.ctrl_min, max=a.ctrl_max)

            if a.trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
                qadr = self.jnt_qposadr[a.trnid0]
                dadr = self.jnt_dofadr[a.trnid0]
                length = q[qadr] * a.gear
                vel = v[dadr] * a.gear
            elif a.trntype == int(mujoco.mjtTrn.mjTRN_TENDON):
                length = torch.zeros((), dtype=self.dtype, device=self.device)
                vel = torch.zeros((), dtype=self.dtype, device=self.device)
                for qadr, dadr, coef in zip(a.tendon_qpos_adr, a.tendon_dof_adr, a.tendon_coef):
                    length = length + coef * q[qadr]
                    vel = vel + coef * v[dadr]
                length = length * a.gear
                vel = vel * a.gear
            else:
                continue

            gain = a.gainprm0
            if a.biastype == int(mujoco.mjtBias.mjBIAS_AFFINE):
                bias = a.biasprm0 + a.biasprm1 * length + a.biasprm2 * vel
            else:
                bias = torch.zeros((), dtype=self.dtype, device=self.device)

            force = gain * u + bias
            if a.forcelimited:
                force = force.clamp(min=a.force_min, max=a.force_max)

            if a.trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
                dadr = self.jnt_dofadr[a.trnid0]
                qfrc = qfrc.index_add(0, torch.tensor([dadr], device=self.device), (force * a.gear).unsqueeze(0))
            elif a.trntype == int(mujoco.mjtTrn.mjTRN_TENDON):
                for dadr, coef in zip(a.tendon_dof_adr, a.tendon_coef):
                    qfrc = qfrc.index_add(
                        0,
                        torch.tensor([dadr], device=self.device),
                        (force * a.gear * coef).unsqueeze(0),
                    )
        return qfrc

    def integrate_qpos(self, q: torch.Tensor, v: torch.Tensor, dt: float) -> torch.Tensor:
        """Differentiable exponential-map configuration update for hinge/slide/free joints."""
        q_next = q.clone()
        for j in range(self.njnt):
            jt = self.jnt_type[j]
            qadr = self.jnt_qposadr[j]
            dadr = self.jnt_dofadr[j]
            if jt == int(mujoco.mjtJoint.mjJNT_FREE):
                pos = q[qadr : qadr + 3] + dt * v[dadr : dadr + 3]
                quat = q[qadr + 3 : qadr + 7]
                omega = v[dadr + 3 : dadr + 6] * dt
                angle = torch.linalg.norm(omega).clamp(min=1e-12)
                half = 0.5 * angle
                dq = torch.cat([torch.cos(half).unsqueeze(0), torch.sin(half) * (omega / angle)], dim=0)
                # Hamilton product quat * dq
                w1, x1, y1, z1 = quat[0], quat[1], quat[2], quat[3]
                w2, x2, y2, z2 = dq[0], dq[1], dq[2], dq[3]
                qnew = torch.stack(
                    [
                        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                    ],
                    dim=0,
                )
                qnew = qnew / torch.linalg.norm(qnew).clamp(min=1e-12)
                q_next = torch.cat([q_next[:qadr], pos, qnew, q_next[qadr + 7 :]], dim=0)
            else:
                val = q[qadr] + dt * v[dadr]
                q_next = torch.cat([q_next[:qadr], val.unsqueeze(0), q_next[qadr + 1 :]], dim=0)
        return q_next
