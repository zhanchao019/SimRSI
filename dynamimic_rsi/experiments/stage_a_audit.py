"""Stage A: Contact Rollout Parity & Causal Action->Object Finite-Difference Gradient Audit."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from dynamimic_rsi.dynamimic_wm import DynaMimicWorldModel
from dynamimic_rsi.mujoco_env import ArmTabletopEnv


def _generate_regime_states(
    env: ArmTabletopEnv, task: str, regime: str, n_states: int = 20, seed: int = 0
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    triples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for _ in range(n_states):
        q = np.zeros(env.model.nq, dtype=np.float64)
        v = rng.normal(0.0, 0.03, size=env.model.nv)
        v[env.puck_dadr : env.puck_dadr + 6] = 0.0
        v[env.drawer_dadr] = 0.0

        if task == "arm_push_puck":
            q[env.drawer_qadr] = 0.0
            if regime == "non_contact":
                q[0:4] = np.array([0.45, -0.55, 1.10, -0.60]) + rng.uniform(-0.08, 0.08, size=4)
                puck_xy = np.array([0.46, -0.05]) + rng.uniform(-0.02, 0.02, size=2)
                u = rng.uniform(-0.4, 0.4, size=4)
            elif regime == "contact_onset":
                q[0:4] = np.array([0.0, -0.24, 1.44, -1.20]) + rng.uniform(-0.015, 0.015, size=4)
                puck_xy = np.array([0.434, 0.0]) + rng.uniform([-0.004, -0.008], [0.004, 0.008])
                u = np.array([0.0, 0.38, -0.26, 0.0]) + rng.uniform(-0.05, 0.05, size=4)
            else:
                q[0:4] = np.array([0.0, -0.21, 1.40, -1.19]) + rng.uniform(-0.015, 0.015, size=4)
                puck_xy = np.array([0.438, 0.0]) + rng.uniform([-0.004, -0.008], [0.004, 0.008])
                v[0:4] = np.array([0.0, 0.15, -0.10, 0.0])
                v[env.puck_dadr] = 0.06
                u = np.array([0.0, 0.45, -0.32, 0.0]) + rng.uniform(-0.06, 0.06, size=4)
            q[env.puck_qadr : env.puck_qadr + 7] = np.array(
                [puck_xy[0], puck_xy[1], 0.025, 1.0, 0.0, 0.0, 0.0]
            )
        else:
            q[env.puck_qadr : env.puck_qadr + 7] = np.array([0.44, 0.08, 0.025, 1.0, 0.0, 0.0, 0.0])
            if regime == "non_contact":
                q[0:4] = np.array([0.30, -0.50, 1.10, -0.60]) + rng.uniform(-0.08, 0.08, size=4)
                q[env.drawer_qadr] = 0.01
                u = rng.uniform(-0.4, 0.4, size=4)
            elif regime == "contact_onset":
                d_init = float(rng.uniform(0.000, 0.008))
                q[0:4] = np.array([-0.478, -0.22, 1.07, -0.85]) + rng.uniform(-0.008, 0.008, size=4)
                q[env.drawer_qadr] = d_init
                u = np.array([0.0, -0.45, 0.45, 0.0]) + rng.uniform(-0.04, 0.04, size=4)
            else:
                d_init = float(rng.uniform(0.012, 0.025))
                q[0:4] = np.array([-0.495, -0.23, 1.13, -0.90]) + rng.uniform(-0.008, 0.008, size=4)
                q[env.drawer_qadr] = d_init
                v[env.drawer_dadr] = 0.04
                u = np.array([0.0, -0.52, 0.50, 0.0]) + rng.uniform(-0.04, 0.04, size=4)

        triples.append((q, v, np.clip(u, -1.0, 1.0)))
    return triples


def _rollout_errors_and_gradients(
    env: ArmTabletopEnv,
    wm: DynaMimicWorldModel,
    triples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    task: str,
    compute_grads: bool = True,
) -> Dict[str, Any]:
    obj_q_slice = (
        slice(env.puck_qadr, env.puck_qadr + 2)
        if task == "arm_push_puck"
        else slice(env.drawer_qadr, env.drawer_qadr + 1)
    )
    scalar_q_idx = env.puck_qadr if task == "arm_push_puck" else env.drawer_qadr

    errs_by_h: Dict[int, List[float]] = {1: [], 5: [], 10: []}
    grad_norms_wm: List[float] = []
    grad_norms_mj: List[float] = []
    cos_sims: List[float] = []

    for idx, (q0, v0, u_nom) in enumerate(triples):
        env.set_state(q0, v0)
        mj_obj_hist = []
        for _ in range(10):
            env.step(u_nom)
            mj_obj_hist.append(env.data.qpos[obj_q_slice].copy())

        with torch.no_grad():
            qw = torch.tensor(q0, dtype=torch.float64)
            vw = torch.tensor(v0, dtype=torch.float64)
            uw = torch.tensor(u_nom, dtype=torch.float64)
            wm_obj_hist = []
            for _ in range(10):
                qw, vw = wm.step(qw, vw, uw)
                wm_obj_hist.append(qw[obj_q_slice].numpy().copy())

        for h in (1, 5, 10):
            errs_by_h[h].append(float(np.linalg.norm(wm_obj_hist[h - 1] - mj_obj_hist[h - 1])))

        if compute_grads and idx < 10:
            eps = 1e-2
            g_mj = np.zeros(env.act_dim, dtype=np.float64)
            for a_i in range(env.act_dim):
                du = np.zeros(env.act_dim, dtype=np.float64)
                du[a_i] = eps
                env.set_state(q0, v0)
                for _ in range(5):
                    env.step(np.clip(u_nom + du, -1.0, 1.0))
                xp = float(env.data.qpos[scalar_q_idx])
                env.set_state(q0, v0)
                for _ in range(5):
                    env.step(np.clip(u_nom - du, -1.0, 1.0))
                xm = float(env.data.qpos[scalar_q_idx])
                g_mj[a_i] = (xp - xm) / (2.0 * eps)

            u_t = torch.tensor(u_nom, dtype=torch.float64, requires_grad=True)
            qw = torch.tensor(q0, dtype=torch.float64)
            vw = torch.tensor(v0, dtype=torch.float64)
            for _ in range(5):
                qw, vw = wm.step(qw, vw, u_t)
            qw[scalar_q_idx].backward()
            g_wm = u_t.grad.detach().numpy()

            n_wm = float(np.linalg.norm(g_wm))
            n_mj = float(np.linalg.norm(g_mj))
            grad_norms_wm.append(n_wm)
            grad_norms_mj.append(n_mj)
            if n_mj > 1e-7:
                cos = float(np.dot(g_wm, g_mj) / (n_wm * n_mj + 1e-12)) if n_wm > 1e-12 else 0.0
                cos_sims.append(cos)

    summary: Dict[str, Any] = {}
    for h in (1, 5, 10):
        arr = np.asarray(errs_by_h[h], dtype=np.float64)
        summary[f"h{h}_err"] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p95": float(np.percentile(arr, 95)),
        }
    if compute_grads:
        summary["causal_grad"] = {
            "mj_fd_norm_mean": float(np.mean(grad_norms_mj)) if grad_norms_mj else 0.0,
            "wm_autograd_norm_mean": float(np.mean(grad_norms_wm)) if grad_norms_wm else 0.0,
            "cosine_sim_mean": float(np.mean(cos_sims)) if cos_sims else 0.0,
            "cosine_sim_median": float(np.median(cos_sims)) if cos_sims else 0.0,
        }
    return summary


def run_stage_a(out_path: str = "/tmp/SimRSI/results/stage_a_contact_audit.json") -> Dict[str, Any]:
    t0 = time.time()
    report: Dict[str, Any] = {"experiment": "Stage_A_Contact_Audit", "tasks": {}}

    for task in ("arm_push_puck", "arm_slide_drawer_open"):
        env = ArmTabletopEnv(task="slide_drawer" if "drawer" in task else "push_puck")
        wm_floor = DynaMimicWorldModel(env.rbm, dt=env.dt, substeps=4, enable_pairwise_object_contact=False)
        wm_mismatched = DynaMimicWorldModel(
            env.rbm, dt=env.dt, substeps=4, contact_kp=180.0, contact_kd=8.0, contact_mu=0.15, enable_pairwise_object_contact=True
        )
        wm_calibrated = DynaMimicWorldModel(
            env.rbm, dt=env.dt, substeps=4, contact_kp=180.0, contact_kd=8.0, contact_mu=0.15, enable_pairwise_object_contact=True
        )

        calib_triples = _generate_regime_states(env, task, "sustained_contact", n_states=12, seed=777)
        ce_pool = []
        for q0, v0, u_nom in calib_triples:
            env.set_state(q0, v0)
            for _ in range(3):
                qc, vc = env.get_state()
                _, m_step = env.step(u_nom)
                qn, vn = env.get_state()
                f_gt = m_step["last_ee_drawer_force"] if "drawer" in task else m_step["last_ee_puck_force"]
                ce_pool.append({
                    "q": torch.tensor(qc, dtype=torch.float64),
                    "v": torch.tensor(vc, dtype=torch.float64),
                    "u": torch.tensor(u_nom, dtype=torch.float64),
                    "q_next": torch.tensor(qn, dtype=torch.float64),
                    "v_next": torch.tensor(vn, dtype=torch.float64),
                    "f_pair_gt": torch.tensor(f_gt, dtype=torch.float64),
                })

        if task == "arm_push_puck":
            q_idx, v_idx, fkey = [env.puck_qadr, env.puck_qadr + 1], [env.puck_dadr, env.puck_dadr + 1], "ee_puck"
        else:
            q_idx, v_idx, fkey = [env.drawer_qadr], [env.drawer_dadr], "ee_drawer_pullbar"

        calib_info = wm_calibrated.fit_on_counterexamples(
            ce_pool, q_idx, v_idx, pair_force_key=fkey, lr=8e-2, n_steps=16, max_batch=20
        )

        task_res: Dict[str, Any] = {"calibration": calib_info, "regimes": {}}
        for r_i, regime in enumerate(("non_contact", "contact_onset", "sustained_contact")):
            triples = _generate_regime_states(env, task, regime, n_states=20, seed=100 + r_i)
            do_grad = regime in ("contact_onset", "sustained_contact")
            task_res["regimes"][regime] = {
                "v02_floor_only": _rollout_errors_and_gradients(env, wm_floor, triples, task, do_grad),
                "v03_mismatched_prior": _rollout_errors_and_gradients(env, wm_mismatched, triples, task, do_grad),
                "v03_ceg_calibrated": _rollout_errors_and_gradients(env, wm_calibrated, triples, task, do_grad),
            }

        g_floor = task_res["regimes"]["contact_onset"]["v02_floor_only"]["causal_grad"]
        g_cal = task_res["regimes"]["contact_onset"]["v03_ceg_calibrated"]["causal_grad"]
        assert g_floor["wm_autograd_norm_mean"] == 0.0, f"{task}: v0.2 floor-only must have 0 object grad"
        assert g_cal["wm_autograd_norm_mean"] > 1e-3, f"{task}: v0.3 calibrated grad vanished"
        assert g_cal["cosine_sim_mean"] > 0.60, f"{task}: Go/No-Go failed cos_sim={g_cal['cosine_sim_mean']:.4f}"

        report["tasks"][task] = task_res

    report["go_no_go_passed"] = True
    report["wall_clock_sec"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Stage A PASS] Saved to {out_path} ({report['wall_clock_sec']}s)")
    return report


if __name__ == "__main__":
    run_stage_a()
