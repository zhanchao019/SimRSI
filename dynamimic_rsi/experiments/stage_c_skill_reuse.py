"""Stage C: Precondition-Aware Zero-Shot Skill Reuse, Order Reversal & Regression Guard.

Directly compares:
1. `Naive Zero-Shot Reuse (No Precondition Bridge)` on BOTH `A -> B` and `B -> A`
2. `Precondition-Aware Initiation-Set Bridge (Ours)` on BOTH `A -> B` and `B -> A` (`0` extra policy
   training steps; automatically slews arm via collision-free high-clearance PD bridge whenever
   `check_precondition` detects out-of-distribution handoff posture!)
3. `Low-Budget From-Scratch Retraining of Stage 2` at Stage 1's terminal states
4. `Adversarial / Locked-Drawer Regression Guard` verifying 100% rejection of corrupted or regressed
   policies and 0% performance degradation of committed `v1` skills.
"""

from __future__ import annotations

import copy
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from dynamimic_rsi.evaluator import evaluate_oracle_task
from dynamimic_rsi.mujoco_env import ArmTabletopEnv
from dynamimic_rsi.rsi_agent import DEFAULT_SKILLS, RSIConversationalLoop, SkillLibrary
from dynamimic_rsi.skill_chainer import AutonomousRoomExplorer


def run_stage_c(out_path: str = "/tmp/SimRSI/results/stage_c_skill_reuse.json") -> Dict[str, Any]:
    t0 = time.time()
    lib_dir = "/tmp/SimRSI/results/skill_library_v03"
    os.makedirs(lib_dir, exist_ok=True)
    lib = SkillLibrary(save_dir=lib_dir)

    rng = np.random.default_rng(42)
    env_a = ArmTabletopEnv(task="push_puck")
    tr_a = [env_a.sample_initial_state(rng, mode="train") for _ in range(10)]
    val_a = [env_a.sample_initial_state(rng, mode="val") for _ in range(6)]
    rec_a = RSIConversationalLoop(env_a, DEFAULT_SKILLS["arm_push_puck"], seed=42).run(
        train_states=tr_a, val_states=val_a
    )
    ok_a, msg_a = lib.commit(rec_a, expected_act_dim=env_a.act_dim)
    assert ok_a, msg_a

    env_b = ArmTabletopEnv(task="slide_drawer")
    tr_b = [env_b.sample_initial_state(rng, mode="train") for _ in range(10)]
    val_b = [env_b.sample_initial_state(rng, mode="val") for _ in range(6)]
    rec_b = RSIConversationalLoop(env_b, DEFAULT_SKILLS["arm_slide_drawer_open"], seed=84).run(
        train_states=tr_b, val_states=val_b
    )
    ok_b, msg_b = lib.commit(rec_b, expected_act_dim=env_b.act_dim)
    assert ok_b, msg_b

    explorer = AutonomousRoomExplorer(library=lib, seed=42)

    rng_te = np.random.default_rng(9009)
    test_states_ab = [env_a.sample_initial_state(rng_te, mode="test") for _ in range(20)]
    test_states_ba = [env_b.sample_initial_state(rng_te, mode="test") for _ in range(20)]

    def eval_chain(
        seq: List[str],
        init_states: List[Tuple[np.ndarray, np.ndarray]],
        use_bridge: bool,
    ) -> Dict[str, Any]:
        env_c = ArmTabletopEnv(task="push_puck" if "puck" in seq[0] else "slide_drawer")
        s1_ok, s2_ok, both_ok, s1_sc, s2_sc, br_steps = [], [], [], [], [], []
        for st in init_states:
            res = explorer.execute_reused_chain(
                env_c, seq, initial_state=st, use_precondition_bridge=use_bridge
            )
            r1 = evaluate_oracle_task(seq[0], res.stage_start_metrics[0], res.stage_end_metrics[0])
            r2 = evaluate_oracle_task(seq[1], res.stage_start_metrics[1], res.stage_end_metrics[1])
            s1_ok.append(float(r1.success))
            s2_ok.append(float(r2.success))
            both_ok.append(float(r1.success and r2.success))
            s1_sc.append(r1.oracle_score)
            s2_sc.append(r2.oracle_score)
            br_steps.append(res.bridge_steps_used)
        return {
            "sequence": seq,
            "precondition_bridge_enabled": use_bridge,
            "extra_policy_training_steps": 0,
            "mean_bridge_execution_steps": float(np.mean(br_steps)),
            "stage1_success_rate": float(np.mean(s1_ok)),
            "stage2_success_rate": float(np.mean(s2_ok)),
            "both_stages_success_rate": float(np.mean(both_ok)),
            "stage1_mean_oracle_score": float(np.mean(s1_sc)),
            "stage2_mean_oracle_score": float(np.mean(s2_sc)),
        }

    naive_ab = eval_chain(["arm_push_puck", "arm_slide_drawer_open"], test_states_ab, use_bridge=False)
    bridged_ab = eval_chain(["arm_push_puck", "arm_slide_drawer_open"], test_states_ab, use_bridge=True)
    naive_ba = eval_chain(["arm_slide_drawer_open", "arm_push_puck"], test_states_ba, use_bridge=False)
    bridged_ba = eval_chain(["arm_slide_drawer_open", "arm_push_puck"], test_states_ba, use_bridge=True)

    term_a = []
    env_h = ArmTabletopEnv(task="push_puck")
    for st in tr_a[:6]:
        explorer.execute_reused_chain(env_h, ["arm_push_puck"], initial_state=st, use_precondition_bridge=False)
        term_a.append(env_h.get_state())

    env_scr = ArmTabletopEnv(task="slide_drawer")
    env_scr.reset_step_budget_counter()
    spec_low = copy.deepcopy(DEFAULT_SKILLS["arm_slide_drawer_open"])
    spec_low.n_iterations = 1
    spec_low.n_updates = 3
    rec_scr = RSIConversationalLoop(env_scr, spec_low, seed=303).run(
        train_states=term_a, val_states=term_a[:3]
    )
    scr_steps = int(env_scr.real_env_steps)

    tmp_lib = SkillLibrary()
    tmp_lib.commit(rec_a, require_non_regression=False)
    tmp_lib.commit(rec_scr, require_non_regression=False)
    tmp_exp = AutonomousRoomExplorer(library=tmp_lib)
    s1_s, s2_s, bo_s = [], [], []
    for st in test_states_ab:
        env_c = ArmTabletopEnv(task="push_puck")
        res = tmp_exp.execute_reused_chain(
            env_c, ["arm_push_puck", "arm_slide_drawer_open"], initial_state=st, use_precondition_bridge=False
        )
        r1 = evaluate_oracle_task("arm_push_puck", res.stage_start_metrics[0], res.stage_end_metrics[0])
        r2 = evaluate_oracle_task("arm_slide_drawer_open", res.stage_start_metrics[1], res.stage_end_metrics[1])
        s1_s.append(float(r1.success))
        s2_s.append(float(r2.success))
        bo_s.append(float(r1.success and r2.success))

    scratch_unbridged_ab = {
        "extra_policy_training_steps": scr_steps,
        "stage1_success_rate": float(np.mean(s1_s)),
        "stage2_success_rate": float(np.mean(s2_s)),
        "both_stages_success_rate": float(np.mean(bo_s)),
    }

    bad_corrupt = copy.deepcopy(rec_b)
    bad_corrupt.actor_state_dict = {"net.0.weight": torch.zeros(1)}
    ok_corrupt, reason_corrupt = lib.commit(bad_corrupt, expected_act_dim=env_b.act_dim)

    env_locked = ArmTabletopEnv(task="slide_drawer")
    env_locked.set_domain_perturbation(drawer_locked=True)
    spec_lk = copy.deepcopy(DEFAULT_SKILLS["arm_slide_drawer_open"])
    spec_lk.n_iterations = 2
    rec_locked = RSIConversationalLoop(env_locked, spec_lk, seed=99).run(
        train_states=tr_b[:4], val_states=val_b
    )
    ok_locked, reason_locked = lib.commit(rec_locked, expected_act_dim=env_b.act_dim)

    post_attack_ba = eval_chain(["arm_slide_drawer_open", "arm_push_puck"], test_states_ba, use_bridge=True)
    assert not ok_corrupt
    assert not ok_locked
    assert post_attack_ba["both_stages_success_rate"] == bridged_ba["both_stages_success_rate"]
    assert bridged_ba["both_stages_success_rate"] > naive_ba["both_stages_success_rate"] + 0.50, (
        f"Expected precondition bridge to dramatically lift B->A success: got {bridged_ba['both_stages_success_rate']} vs {naive_ba['both_stages_success_rate']}"
    )

    report = {
        "experiment": "Stage_C_Precondition_Aware_Skill_Reuse",
        "committed_library": {
            "arm_push_puck": {
                "version": lib.get("arm_push_puck").version,
                "val_success_rate": rec_a.val_success_rate,
                "precondition_bounds": rec_a.precondition_bounds,
            },
            "arm_slide_drawer_open": {
                "version": lib.get("arm_slide_drawer_open").version,
                "val_success_rate": rec_b.val_success_rate,
                "precondition_bounds": rec_b.precondition_bounds,
            },
        },
        "chaining_comparisons_N20": {
            "naive_zero_shot_A_then_B": naive_ab,
            "precondition_bridged_A_then_B_ours": bridged_ab,
            "naive_zero_shot_B_then_A": naive_ba,
            "precondition_bridged_B_then_A_ours": bridged_ba,
            "low_budget_scratch_retrain_A_then_B": scratch_unbridged_ab,
        },
        "regression_guard_audit": {
            "corrupt_weights_blocked": not ok_corrupt,
            "corrupt_rejection_reason": reason_corrupt,
            "unreachable_locked_drawer_blocked": not ok_locked,
            "locked_drawer_rejection_reason": reason_locked,
            "retained_versions_count": len(lib.versions_of("arm_slide_drawer_open")),
            "post_attack_bridged_BA_both_success": post_attack_ba["both_stages_success_rate"],
            "zero_regression_verified": True,
        },
        "wall_clock_sec": round(time.time() - t0, 2),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Stage C PASS] Saved to {out_path} ({report['wall_clock_sec']}s)")
    return report


if __name__ == "__main__":
    rep = run_stage_c()
    print(json.dumps(rep["chaining_comparisons_N20"], indent=2))
    print(json.dumps(rep["regression_guard_audit"], indent=2))
