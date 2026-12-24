"""Unit & integration test suite for DynaMimic-RSI Phase 2 (custom + real Menagerie robots)."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from dynamimic_rsi import (
    AutonomousRoomExplorer,
    DifferentiableRewardSandbox,
    DifferentiableRigidBodyModel,
    DynaMimicWorldModel,
    MenagerieFrankaEnv,
    MenagerieG1Env,
    RSIConversationalLoop,
    ReplayRenderer,
    make_env,
)
from dynamimic_rsi.mujoco_env import MENAGERIE_ROOT
from dynamimic_rsi.rsi_agent import DEFAULT_SKILLS


def _parity_check(model: mujoco.MjModel, seed: int = 42, use_keyframe: bool = True):
    d = mujoco.MjData(model)
    if use_keyframe and model.nkey > 0:
        mujoco.mj_resetDataKeyframe(model, d, 0)
    rng = np.random.default_rng(seed)
    d.qpos[:] = d.qpos[:] + 0.05 * rng.standard_normal(model.nq)
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            adr = model.jnt_qposadr[j]
            q4 = d.qpos[adr + 3 : adr + 7]
            d.qpos[adr + 3 : adr + 7] = q4 / np.linalg.norm(q4)
    d.qvel[:] = 0.25 * rng.standard_normal(model.nv)
    for i in range(model.nu):
        if model.actuator_ctrllimited[i]:
            lo, hi = model.actuator_ctrlrange[i]
            d.ctrl[i] = np.clip(d.ctrl[i] + 0.05 * rng.standard_normal(), lo, hi)
        else:
            d.ctrl[i] = 0.2 * rng.standard_normal()
    mujoco.mj_forward(model, d)

    M_mj = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, d, M_mj)
    bias_mj = d.qfrc_bias.copy()
    act_mj = d.qfrc_actuator.copy()

    bid = model.nbody - 1
    Jp_mj = np.zeros((3, model.nv))
    Jr_mj = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, d, Jp_mj, Jr_mj, bid)

    rbm = DifferentiableRigidBodyModel(model, dtype=torch.float64)
    q = torch.tensor(d.qpos, dtype=torch.float64)
    v = torch.tensor(d.qvel, dtype=torch.float64)
    u = torch.tensor(d.ctrl, dtype=torch.float64)

    M_pt = rbm.mass_matrix(q).numpy()
    bias_pt = rbm.bias_forces(q, v).numpy()
    act_pt = rbm.compute_actuator_torques(q, v, u).numpy()
    Jp_pt, Jr_pt = rbm.body_jacobian(q, bid)

    return {
        "M": float(np.max(np.abs(M_pt - M_mj))),
        "bias": float(np.max(np.abs(bias_pt - bias_mj))),
        "act": float(np.max(np.abs(act_pt - act_mj))),
        "Jp": float(np.max(np.abs(Jp_pt.numpy() - Jp_mj))),
        "Jr": float(np.max(np.abs(Jr_pt.numpy() - Jr_mj))),
    }


class TestDynaMimicPhase2(unittest.TestCase):
    def test_custom_arm_parity(self):
        env = make_env("arm_push_puck")
        err = _parity_check(env.model, seed=1, use_keyframe=False)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"arm {k} err={val}")

    def test_custom_humanoid_parity(self):
        env = make_env("humanoid_crouch_to_stand_recovery")
        err = _parity_check(env.model, seed=2, use_keyframe=False)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"humanoid {k} err={val}")

    def test_menagerie_franka_crba_rnea_jac(self):
        path = os.path.join(MENAGERIE_ROOT, "franka_emika_panda", "scene.xml")
        m = mujoco.MjModel.from_xml_path(path)
        err = _parity_check(m, seed=42, use_keyframe=True)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"franka {k} err={val}")

    def test_menagerie_unitree_g1_crba_rnea_jac(self):
        path = os.path.join(MENAGERIE_ROOT, "unitree_g1", "scene.xml")
        m = mujoco.MjModel.from_xml_path(path)
        err = _parity_check(m, seed=42, use_keyframe=True)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"unitree_g1 {k} err={val}")

    def test_reward_sandbox_blocks_unsafe_code(self):
        with self.assertRaises(ValueError):
            DifferentiableRewardSandbox("import os\ndef compute_reward(s): return s['x']")
        sb = DifferentiableRewardSandbox("def compute_reward(s): return -torch.sum(s['x']**2)")
        out = sb({"x": torch.tensor([1.0, 2.0])})
        self.assertAlmostEqual(float(out.item()), -5.0)

    def test_contact_cone_gradient(self):
        env = make_env("humanoid_crouch_to_stand_recovery")
        wm = DynaMimicWorldModel(env.rbm, dt=env.dt, contact_body_names=["l_foot", "r_foot"])
        pz = torch.tensor(-0.01, dtype=torch.float64, requires_grad=True)
        vel = torch.tensor([0.2, -0.1, -0.3], dtype=torch.float64, requires_grad=True)
        fw, fn = wm.smooth_contact_force(pz, vel)
        fn.backward()
        self.assertGreater(float(fn.item()), 0.0)
        self.assertLess(float(pz.grad.item()), 0.0)

    def test_autonomous_arm_chaining_and_renderer(self):
        explorer = AutonomousRoomExplorer(seed=42)
        res = explorer.explore_and_chain("arm", record_trajectory=True)
        self.assertTrue(res.continuous_no_reset)
        self.assertEqual(len(res.stage_records), 2)
        self.assertGreater(len(res.trajectory), 50)
        env = make_env("arm_push_puck")
        renderer = ReplayRenderer(env.model, width=240, height=180)
        out = renderer.save_contact_sheet(
            res.trajectory, "/tmp/test_arm_chain_sheet.png", n_frames=6
        )
        self.assertTrue(os.path.exists(out))
        self.assertGreater(os.path.getsize(out), 1000)


if __name__ == "__main__":
    unittest.main()
