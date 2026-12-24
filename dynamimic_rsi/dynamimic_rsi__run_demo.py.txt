"""Phase 2 verification & demo runner: parity, Menagerie RSI, continuous chaining & rendering."""

from __future__ import annotations

import os
import time
import zipfile

import mujoco
import numpy as np
import torch

from dynamimic_rsi import (
    AutonomousRoomExplorer,
    DifferentiableRigidBodyModel,
    RSIConversationalLoop,
    ReplayRenderer,
    SkillLibrary,
    make_env,
)
from dynamimic_rsi.mujoco_env import MENAGERIE_ROOT
from dynamimic_rsi.rsi_agent import DEFAULT_SKILLS, rollout_env
from dynamimic_rsi.shac_policy import SHACActor
from dynamimic_rsi.tests.test_all import _parity_check


def run_parity_table() -> None:
    print("=== 1. FLOAT64 PARITY VS MUJOCO 4.2.0 ===")
    specs = [
        ("arm", make_env("arm_push_puck").model, False, 1),
        ("humanoid", make_env("humanoid_crouch_to_stand_recovery").model, False, 2),
        ("franka_emika_panda", mujoco.MjModel.from_xml_path(os.path.join(MENAGERIE_ROOT, "franka_emika_panda", "scene.xml")), True, 42),
        ("unitree_g1", mujoco.MjModel.from_xml_path(os.path.join(MENAGERIE_ROOT, "unitree_g1", "scene.xml")), True, 42),
    ]
    for name, m, use_key, seed in specs:
        err = _parity_check(m, seed=seed, use_keyframe=use_key)
        print(
            f"[{name}] nq={m.nq} nv={m.nv} nu={m.nu} | "
            f"|M|={err['M']:.3e} |bias|={err['bias']:.3e} |act|={err['act']:.3e} "
            f"|Jp|={err['Jp']:.3e} |Jr|={err['Jr']:.3e}"
        )


def run_menagerie_rsi() -> None:
    print("\n=== 2. REAL MENAGERIE CLOSED-LOOP DYNAMIMIC-RSI ===")
    for skill_name, key in [
        ("franka_home_reach_target", "ee_target_dist"),
        ("g1_stand_balance_and_lean", "hand_target_dist"),
    ]:
        t0 = time.time()
        env = make_env(skill_name)
        spec = DEFAULT_SKILLS[skill_name]
        loop = RSIConversationalLoop(env, spec, seed=42, lr_actor=spec.lr_actor, lr_critic=spec.lr_critic)
        rec = loop.run()
        dt = time.time() - t0
        b_val = rec.baseline_metrics[key]
        f_val = rec.final_metrics[key]
        extra = ""
        if "upright_z" in rec.final_metrics:
            extra = (
                f", pelvis_h: {rec.final_metrics['pelvis_height']:.4f}"
                f", upright_z: {rec.final_metrics['upright_z']:.4f}"
            )
        print(
            f"[{skill_name}] verdict={rec.verdict} score: {rec.baseline_score:.4f} -> {rec.final_score:.4f} | "
            f"{key}: {b_val:.4f} -> {f_val:.4f}{extra} | time={dt:.1f}s"
        )
        for h in rec.history:
            print(
                f"  i{h['iter']} {h['decision']} score={h['score']:.4f} best={h['best_score']:.4f} wm_ret={h['wm_return']:.4f}"
            )
        actor = SHACActor(
            env.obs_dim,
            env.act_dim,
            hidden_dim=64,
            ctrl_low=env.rbm.ctrl_low,
            ctrl_high=env.rbm.ctrl_high,
            default_ctrl=torch.tensor(env.default_ctrl, dtype=torch.float64),
            residual_scale=spec.residual_scale,
        )
        actor.load_state_dict(rec.actor_state_dict)
        _, _, traj = rollout_env(env, actor, spec.eval_steps, record_frames=True)
        renderer = ReplayRenderer(env.model)
        out = renderer.save_contact_sheet(
            traj, f"/tmp/dynamimic_rsi_contact_sheet_{skill_name}.png", n_frames=6, title_prefix=skill_name[:6]
        )
        print(f"  rendered: {out} (backend={renderer.backend}, bytes={os.path.getsize(out)})")


def run_continuous_chaining() -> None:
    print("\n=== 3. CONTINUOUS MULTI-SKILL CHAINING (NO HARD RESET) ===")
    lib = SkillLibrary()
    explorer = AutonomousRoomExplorer(library=lib, seed=42)
    for domain in ("arm", "unitree_g1"):
        res = explorer.explore_and_chain(domain, record_trajectory=True)
        print(f"[{domain}] sequence={res.skill_sequence} continuous_no_reset={res.continuous_no_reset} frames={len(res.trajectory)}")
        for rec, m0, m1 in zip(res.stage_records, res.stage_start_metrics, res.stage_end_metrics):
            if domain == "arm":
                detail = f"puck_dist={m0['puck_goal_dist']:.4f}->{m1['puck_goal_dist']:.4f} drawer={m0['drawer_pos']:.4f}->{m1['drawer_pos']:.4f}"
            else:
                detail = (
                    f"hand_dist={m0['hand_target_dist']:.4f}->{m1['hand_target_dist']:.4f} "
                    f"h={m0['pelvis_height']:.4f}->{m1['pelvis_height']:.4f} up={m1['upright_z']:.4f}"
                )
            print(f"  stage {rec.name}: verdict={rec.verdict} score={rec.baseline_score:.4f}->{rec.final_score:.4f} | {detail}")
        env = make_env(res.skill_sequence[0])
        renderer = ReplayRenderer(env.model)
        out = renderer.save_contact_sheet(
            res.trajectory, f"/tmp/dynamimic_rsi_contact_sheet_chain_{domain}.png", n_frames=6, title_prefix=domain
        )
        print(f"  rendered: {out} (backend={renderer.backend}, bytes={os.path.getsize(out)})")


def build_zip(out_zip: str = "/tmp/dynamimic_rsi_pytorch.zip") -> None:
    root = "/tmp/dynamimic_rsi"
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for dirpath, _, filenames in os.walk(root):
            if "__pycache__" in dirpath:
                continue
            for fn in sorted(filenames):
                if fn.endswith(".pyc"):
                    continue
                fp = os.path.join(dirpath, fn)
                arc = os.path.relpath(fp, "/tmp")
                zf.write(fp, arc)
    print(f"\n=== 4. ARCHIVE BUILT ===\n{out_zip} ({os.path.getsize(out_zip)} bytes)")


if __name__ == "__main__":
    run_parity_table()
    run_menagerie_rsi()
    run_continuous_chaining()
    build_zip()
