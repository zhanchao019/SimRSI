"""Comprehensive v0.3.0 Unit & Integration Test Suite for SimRSI (10 Peer-Review Verification Gates)."""

from __future__ import annotations

import copy
import os
import unittest

import mujoco
import numpy as np
import torch

from dynamimic_rsi import (
    ArmTabletopEnv,
    AutonomousRoomExplorer,
    DifferentiableRewardSandbox,
    DifferentiableRigidBodyModel,
    DynaMimicWorldModel,
    ReplayRenderer,
    SkillLibrary,
    SkillRecord,
    evaluate_oracle_task,
    make_env,
)
from dynamimic_rsi.mujoco_env import MENAGERIE_ROOT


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


class TestSimRSIv03(unittest.TestCase):
    def test_01_custom_arm_parity(self):
        env = make_env("arm_push_puck")
        err = _parity_check(env.model, seed=1, use_keyframe=False)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"arm {k} err={val}")

    def test_02_custom_humanoid_parity(self):
        env = make_env("humanoid_crouch_to_stand_recovery")
        err = _parity_check(env.model, seed=2, use_keyframe=False)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"humanoid {k} err={val}")

    def test_03_menagerie_franka_crba_rnea_jac(self):
        path = os.path.join(MENAGERIE_ROOT, "franka_emika_panda", "scene.xml")
        m = mujoco.MjModel.from_xml_path(path)
        err = _parity_check(m, seed=42, use_keyframe=True)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"franka {k} err={val}")

    def test_04_menagerie_unitree_g1_crba_rnea_jac(self):
        path = os.path.join(MENAGERIE_ROOT, "unitree_g1", "scene.xml")
        m = mujoco.MjModel.from_xml_path(path)
        err = _parity_check(m, seed=42, use_keyframe=True)
        for k, val in err.items():
            self.assertLess(val, 1e-10, f"unitree_g1 {k} err={val}")

    def test_05_subprocess_reward_sandbox(self):
        for bad_code in [
            "import os\ndef compute_reward(s): return s['x']",
            "def compute_reward(s): return s['__class__']",
            "def compute_reward(s):\n    while True: pass\n    return s['x']",
            "def compute_reward(s): return torch.tensor(1.0, dtype=torch.float64)",
        ]:
            with self.assertRaises(ValueError):
                DifferentiableRewardSandbox(bad_code)
        sb = DifferentiableRewardSandbox("def compute_reward(s): return -torch.sum(s['x']**2)")
        out = sb({"x": torch.tensor([1.0, 2.0], dtype=torch.float64)})
        self.assertAlmostEqual(float(out.item()), -5.0)

    def test_06_oracle_counterexample_predicates(self):
        r_puck_far = evaluate_oracle_task(
            "arm_push_puck",
            {"puck_goal_dist": 0.100},
            {"puck_goal_dist": 0.074, "puck_speed": 0.01, "ee_puck_impulse": 0.20, "puck_z": 0.025},
        )
        self.assertFalse(r_puck_far.success)
        r_puck_no_touch = evaluate_oracle_task(
            "arm_push_puck",
            {"puck_goal_dist": 0.100},
            {"puck_goal_dist": 0.020, "puck_speed": 0.01, "ee_puck_impulse": 0.0, "puck_z": 0.025},
        )
        self.assertFalse(r_puck_no_touch.success)

        r_drw_neg = evaluate_oracle_task(
            "arm_slide_drawer_open",
            {"drawer_open_disp": 0.0},
            {"drawer_open_disp": -0.05, "drawer_vel": 0.0, "ee_drawer_impulse": 0.50},
        )
        self.assertFalse(r_drw_neg.success)

        r_box = evaluate_oracle_task(
            "humanoid_walk_and_touch_box",
            {"pelvis_x": 0.0},
            {"pelvis_height": 0.72, "upright_z": 0.96, "dist_to_box": 0.65, "box_contact_impulse": 0.0, "ncon": 0},
        )
        self.assertFalse(r_box.success)

        r_g1_fall = evaluate_oracle_task(
            "g1_stand_balance_and_lean",
            {"hand_target_dist": 0.30},
            {"hand_target_dist": 0.15, "pelvis_height": 0.50, "upright_z": 0.60},
        )
        r_g1_stand = evaluate_oracle_task(
            "g1_stand_balance_and_lean",
            {"hand_target_dist": 0.30},
            {"hand_target_dist": 0.29, "pelvis_height": 0.74, "upright_z": 0.98},
        )
        self.assertFalse(r_g1_fall.constraint_ok)
        self.assertFalse(r_g1_fall.success)
        self.assertLess(r_g1_fall.selection_key, r_g1_stand.selection_key)

    def test_07_pairwise_contact_causal_gradient(self):
        env = ArmTabletopEnv(task="push_puck")
        q0, v0 = env.sample_initial_state(np.random.default_rng(7), mode="nominal")
        q0[:4] = np.array([0.0, -0.31, 1.54, -1.23])
        wm_off = DynaMimicWorldModel(env.rbm, dt=env.dt, substeps=4, enable_pairwise_object_contact=False)
        wm_on = DynaMimicWorldModel(env.rbm, dt=env.dt, substeps=4, enable_pairwise_object_contact=True)

        u_off = torch.tensor([0.0, 0.35, -0.25, 0.0], dtype=torch.float64, requires_grad=True)
        q_f, v_f = torch.tensor(q0), torch.tensor(v0)
        for _ in range(4):
            q_f, v_f = wm_off.step(q_f, v_f, u_off)
        q_f[env.puck_qadr].backward()
        self.assertEqual(float(torch.linalg.norm(u_off.grad).item()), 0.0)

        u_on = torch.tensor([0.0, 0.35, -0.25, 0.0], dtype=torch.float64, requires_grad=True)
        q_t, v_t = torch.tensor(q0), torch.tensor(v0)
        for _ in range(4):
            q_t, v_t = wm_on.step(q_t, v_t, u_on)
        q_t[env.puck_qadr].backward()
        self.assertGreater(float(torch.linalg.norm(u_on.grad).item()), 1e-3)

    def test_08_skill_library_regression_guard(self):
        lib = SkillLibrary()
        sd_valid = {
            "ctrl_low": -torch.ones(4, dtype=torch.float64),
            "ctrl_high": torch.ones(4, dtype=torch.float64),
            "default_ctrl": torch.zeros(4, dtype=torch.float64),
            "ctrl_half": torch.ones(4, dtype=torch.float64),
            "net.0.weight": torch.ones((64, 23), dtype=torch.float64),
        }
        rec_v1 = SkillRecord(
            name="arm_slide_drawer_open",
            verdict="SUCCESS",
            baseline_metrics={},
            final_metrics={},
            baseline_score=0.0,
            final_score=1.8,
            actor_state_dict=sd_valid,
            val_constraint_rate=1.0,
            val_success_rate=0.83,
        )
        ok1, _ = lib.commit(rec_v1, expected_act_dim=4)
        self.assertTrue(ok1)

        rec_worse = copy.deepcopy(rec_v1)
        rec_worse.val_success_rate = 0.33
        ok2, reason2 = lib.commit(rec_worse, expected_act_dim=4)
        self.assertFalse(ok2)
        self.assertIn("REJECTED_REGRESSION", reason2)
        self.assertEqual(lib.get("arm_slide_drawer_open").val_success_rate, 0.83)

    def test_09_contact_cone_gradient(self):
        env = make_env("humanoid_crouch_to_stand_recovery")
        wm = DynaMimicWorldModel(env.rbm, dt=env.dt, contact_body_names=["l_foot", "r_foot"])
        pz = torch.tensor(-0.01, dtype=torch.float64, requires_grad=True)
        vel = torch.tensor([0.2, -0.1, -0.3], dtype=torch.float64, requires_grad=True)
        _, fn = wm.smooth_contact_force(pz, vel)
        fn.backward()
        self.assertGreater(float(fn.item()), 0.0)
        self.assertLess(float(pz.grad.item()), 0.0)

    def test_10_autonomous_arm_chaining_and_renderer(self):
        explorer = AutonomousRoomExplorer(seed=42)
        res = explorer.explore_and_chain("arm", record_trajectory=True, use_precondition_bridge=True)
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
