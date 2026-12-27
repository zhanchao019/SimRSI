"""Stage B: Equal-Budget Multi-Seed Ablation Across 3 Tasks (Including Friction-Sensitive Icy Stop).

Evaluates 4 methods across 3 seeds (`[0, 1, 2]`) on held-out `D_test` (`N=24`, `±15%` friction/mass OOD)
under an identical real-MuJoCo simulation budget (`B <= 1275` steps):
  1. `mujo_model_free_pg`
  2. `shac_v02_no_pair_contact`
  3. `shac_fixed_mismatched_surrogate`
  4. `ceg_wm_shac_ours` (Counterexample-Guided Differentiable World-Model Refinement)
Across 3 tasks (all using PURE object-state objectives with zero `-ee_puck_dist` / `-ee_handle_dist` cheats!):
  - `arm_push_puck` (nominal tabletop push-and-stop)
  - `arm_slide_drawer_open` (signed U-handle drawer opening)
  - `arm_low_friction_narrow_stop` (icy low-drag tabletop narrow-target braking)

Supports checkpointed incremental execution (`--task <task_name>`) so runs can be resumed or executed per-task!
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from dynamimic_rsi.evaluator import evaluate_oracle_task
from dynamimic_rsi.mujoco_env import ArmTabletopEnv, make_env
from dynamimic_rsi.rsi_agent import (
    DEFAULT_SKILLS,
    RSIConversationalLoop,
    evaluate_policy_on_states,
    rollout_env,
)
from dynamimic_rsi.sandbox import SubprocessRewardSandbox
from dynamimic_rsi.shac_policy import SHACActor, SHACCritic


def _build_datasets(
    env: ArmTabletopEnv, train_seed: int
) -> Tuple[
    List[Tuple[np.ndarray, np.ndarray]],
    List[Tuple[np.ndarray, np.ndarray]],
    List[Tuple[np.ndarray, np.ndarray, float, float]],
]:
    rng_tr = np.random.default_rng(300 + train_seed)
    rng_val = np.random.default_rng(1001)
    rng_te = np.random.default_rng(2002)

    d_train = [env.sample_initial_state(rng_tr, mode="train") for _ in range(12)]
    d_val = [env.sample_initial_state(rng_val, mode="val") for _ in range(6)]
    d_test = []
    for _ in range(24):
        q, v = env.sample_initial_state(rng_te, mode="test")
        fric_s = float(rng_te.uniform(0.85, 1.15))
        mass_s = float(rng_te.uniform(0.85, 1.15))
        d_test.append((q, v, fric_s, mass_s))
    return d_train, d_val, d_test


def _evaluate_blind_test(
    env: ArmTabletopEnv,
    task_name: str,
    actor: SHACActor,
    wm,
    d_test: List[Tuple[np.ndarray, np.ndarray, float, float]],
    steps: int,
) -> Dict[str, float]:
    succs, viols, errs, imps, scores, wm_mses = [], [], [], [], [], []
    obj_q_idx = (
        [env.drawer_qadr] if env.task == "slide_drawer" else [env.puck_qadr, env.puck_qadr + 1]
    )

    for idx, (q0, v0, fric_s, mass_s) in enumerate(d_test):
        env.set_domain_perturbation(friction_scale=fric_s, mass_scale=mass_s)
        collect_tr = (wm is not None) and (idx < 6)
        m0, m1, tr = rollout_env(
            env, actor, steps, initial_state=(q0, v0), collect_transitions=collect_tr
        )
        res = evaluate_oracle_task(task_name, m0, m1)
        succs.append(float(res.success))
        viols.append(float(not res.constraint_ok))
        errs.append(float(res.target_error))
        imps.append(float(res.contact_impulse))
        scores.append(float(res.oracle_score))

        if collect_tr and wm is not None:
            with torch.no_grad():
                for step_tr in tr[:10]:
                    qp, _ = wm.step(step_tr["q"], step_tr["v"], step_tr["u"])
                    diff = qp[obj_q_idx] - step_tr["q_next"][obj_q_idx]
                    wm_mses.append(float(torch.mean(diff * diff).item()))

    env.set_domain_perturbation(1.0, 1.0)
    return {
        "test_success_rate": float(np.mean(succs)),
        "constraint_violation_rate": float(np.mean(viols)),
        "final_target_error_m": float(np.mean(errs)),
        "contact_impulse_Ns": float(np.mean(imps)),
        "oracle_score": float(np.mean(scores)),
        "wm_object_step_mse": float(np.mean(wm_mses)) if wm_mses else 0.0,
    }


def _run_model_free_pg(
    env: ArmTabletopEnv,
    task_name: str,
    d_train: List[Tuple[np.ndarray, np.ndarray]],
    d_val: List[Tuple[np.ndarray, np.ndarray]],
    steps: int,
    budget_steps: int,
    seed: int,
) -> Tuple[SHACActor, List[Dict[str, Any]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    spec = DEFAULT_SKILLS[task_name]
    actor = SHACActor(
        env.obs_dim,
        env.act_dim,
        hidden_dim=64,
        ctrl_low=env.rbm.ctrl_low,
        ctrl_high=env.rbm.ctrl_high,
        default_ctrl=torch.tensor(env.default_ctrl, dtype=torch.float64),
        residual_scale=spec.residual_scale,
    )
    critic = SHACCritic(env.obs_dim, hidden_dim=64)
    log_std = torch.nn.Parameter(torch.full((env.act_dim,), -1.2, dtype=torch.float64))
    opt_a = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=3e-3)
    opt_c = torch.optim.Adam(critic.parameters(), lr=5e-3)
    rew_eval = SubprocessRewardSandbox(spec.reward_code)

    val0 = evaluate_policy_on_states(env, task_name, actor, d_val, steps)
    best_rank = val0["rank_key"]
    best_sd = copy.deepcopy(actor.state_dict())
    curve = [{"real_steps": env.real_env_steps, "val_success": val0["success_rate"], "val_score": val0["mean_score"]}]

    ep_idx = 0
    val_cost = len(d_val) * steps
    while env.real_env_steps + (4 * steps) + val_cost <= budget_steps:
        batch_logp, batch_ret, batch_obs = [], [], []
        for _ in range(4):
            q0, v0 = d_train[ep_idx % len(d_train)]
            ep_idx += 1
            env.set_state(q0, v0)
            ep_logp, ep_rews, ep_obs = [], [], []
            for _ in range(steps):
                obs_t = torch.tensor(env.get_obs(), dtype=torch.float64)
                mean_u = actor(obs_t.unsqueeze(0)).squeeze(0)
                std_u = torch.exp(log_std).clamp(0.05, 0.5)
                dist = torch.distributions.Normal(mean_u, std_u)
                u_samp = dist.sample()
                logp = dist.log_prob(u_samp).sum()
                env.step(u_samp.detach().clamp(-1.0, 1.0).numpy())
                qn, vn = env.get_state()
                s_dict = env.state_tensor_fn(
                    torch.tensor(qn, dtype=torch.float64),
                    torch.tensor(vn, dtype=torch.float64),
                    u_samp.detach(),
                )
                with torch.no_grad():
                    r_val = float(rew_eval(s_dict).item())
                ep_obs.append(obs_t)
                ep_logp.append(logp)
                ep_rews.append(r_val)

            g = 0.0
            rets = []
            for r in reversed(ep_rews):
                g = r + 0.98 * g
                rets.append(g)
            rets.reverse()
            batch_logp.extend(ep_logp)
            batch_ret.extend(rets)
            batch_obs.extend(ep_obs)

        obs_mat = torch.stack(batch_obs, dim=0)
        ret_vec = torch.tensor(batch_ret, dtype=torch.float64)
        with torch.no_grad():
            adv = ret_vec - critic(obs_mat)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)

        opt_a.zero_grad()
        pg_loss = -(torch.stack(batch_logp) * adv).mean()
        pg_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
        opt_a.step()

        opt_c.zero_grad()
        c_loss = F.mse_loss(critic(obs_mat), ret_vec)
        c_loss.backward()
        opt_c.step()

        val_it = evaluate_policy_on_states(env, task_name, actor, d_val, steps)
        if val_it["rank_key"] >= best_rank:
            best_rank = val_it["rank_key"]
            best_sd = copy.deepcopy(actor.state_dict())
        curve.append({"real_steps": env.real_env_steps, "val_success": val_it["success_rate"], "val_score": val_it["mean_score"]})

    actor.load_state_dict(best_sd)
    return actor, curve


def run_single_job(task_name: str, method: str, seed: int, budget_steps: int = 1275) -> Dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.time()
    env: ArmTabletopEnv = make_env(task_name)  # type: ignore[assignment]
    d_train, d_val, d_test = _build_datasets(env, train_seed=seed)
    spec = copy.deepcopy(DEFAULT_SKILLS[task_name])
    spec.eval_steps = 35
    spec.n_iterations = 5
    spec.n_updates = 4
    env.reset_step_budget_counter()

    if method == "mujo_model_free_pg":
        actor, curve = _run_model_free_pg(env, task_name, d_train, d_val, spec.eval_steps, budget_steps, seed)
        used_steps = int(env.real_env_steps)
        wm_ref = None
    else:
        is_ice = task_name == "arm_low_friction_narrow_stop"
        if method == "shac_v02_no_pair_contact":
            kp, kd, mu, p_mu, drag_ov = 900.0, 35.0, 0.60, 0.60, (14.8 if is_ice else 0.01)
            pair_on, ceg_on, rew_rev = False, False, False
        elif method == "shac_fixed_mismatched_surrogate":
            if is_ice:
                kp, kd, mu, p_mu, drag_ov = 60.0, 2.0, 0.90, 0.90, 14.8
            else:
                kp, kd, mu, p_mu, drag_ov = 110.0, 3.0, 0.06, 0.06, 0.01
            pair_on, ceg_on, rew_rev = True, False, False
        elif method == "ceg_wm_shac_ours":
            if is_ice:
                kp, kd, mu, p_mu, drag_ov = 60.0, 2.0, 0.90, 0.90, 14.8
            else:
                kp, kd, mu, p_mu, drag_ov = 110.0, 3.0, 0.06, 0.06, 0.01
            pair_on, ceg_on, rew_rev = True, True, True
        else:
            raise ValueError(method)

        loop = RSIConversationalLoop(
            env,
            spec,
            seed=seed * 101 + 42,
            contact_kp=kp,
            contact_kd=kd,
            contact_mu=mu,
            init_plane_mu=p_mu,
            init_object_drag_override=drag_ov,
            enable_pairwise_object_contact=pair_on,
            enable_ceg_wm_refinement=ceg_on,
            enable_adaptive_reward_revision=rew_rev,
        )
        rec = loop.run(train_states=d_train, val_states=d_val)
        used_steps = int(env.real_env_steps)
        actor = loop.actor
        wm_ref = loop.wm
        curve = [
            {
                "iter": h["iter"],
                "decision": h["decision"],
                "val_success": h["val_success_rate"],
                "val_score": h["score"],
                "wm_fit": h["wm_fit"],
            }
            for h in rec.history
        ]

    wall_sec = round(time.time() - t0, 2)
    test_metrics = _evaluate_blind_test(env, task_name, actor, wm_ref, d_test, spec.eval_steps)
    return {
        "task": task_name,
        "method": method,
        "seed": seed,
        "real_env_steps_used": used_steps,
        "budget_steps": budget_steps,
        "wall_clock_sec": wall_sec,
        **test_metrics,
        "learning_curve": curve,
    }


def run_stage_b(
    out_path: str = "/tmp/SimRSI/results/stage_b_ablation.json",
    only_task: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    all_tasks = ["arm_push_puck", "arm_slide_drawer_open", "arm_low_friction_narrow_stop"]
    methods = [
        "mujo_model_free_pg",
        "shac_v02_no_pair_contact",
        "shac_fixed_mismatched_surrogate",
        "ceg_wm_shac_ours",
    ]
    seeds = [0, 1, 2]
    budget = 1275

    existing_runs: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            for r in prev.get("per_seed_runs", []):
                existing_runs[(r["task"], r["method"], int(r["seed"]))] = r
        except Exception:
            pass

    target_tasks = [only_task] if only_task else all_tasks
    jobs = [
        (t, m, s, budget)
        for t in target_tasks
        for m in methods
        for s in seeds
        if (t, m, s) not in existing_runs or only_task == t
    ]

    max_workers = min(2, os.cpu_count() or 2)
    print(f"[Stage B] Running {len(jobs)} jobs across {max_workers} workers (budget={budget} real steps)...")
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(run_single_job, *jb): jb for jb in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            existing_runs[(res["task"], res["method"], int(res["seed"]))] = res
            print(
                f"  done [{res['task']:28s} | {res['method']:31s} | s{res['seed']}] "
                f"succ={res['test_success_rate']:.3f} err={res['final_target_error_m']:.4f}m "
                f"imp={res['contact_impulse_Ns']:.3f}Ns steps={res['real_env_steps_used']} ({res['wall_clock_sec']}s)",
                flush=True,
            )

    raw_runs = list(existing_runs.values())
    raw_runs.sort(key=lambda r: (all_tasks.index(r["task"]), methods.index(r["method"]), r["seed"]))

    aggregated: Dict[str, Dict[str, Any]] = {}
    for t in all_tasks:
        t_runs = [r for r in raw_runs if r["task"] == t]
        if not t_runs:
            continue
        aggregated[t] = {}
        for m in methods:
            sub = [r for r in t_runs if r["method"] == m]
            if not sub:
                continue

            def stat(key: str) -> Dict[str, float]:
                vals = [r[key] for r in sub]
                return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

            aggregated[t][m] = {
                "n_seeds": len(sub),
                "test_success_rate": stat("test_success_rate"),
                "constraint_violation_rate": stat("constraint_violation_rate"),
                "final_target_error_m": stat("final_target_error_m"),
                "contact_impulse_Ns": stat("contact_impulse_Ns"),
                "oracle_score": stat("oracle_score"),
                "wm_object_step_mse": stat("wm_object_step_mse"),
                "real_env_steps_used": int(np.mean([r["real_env_steps_used"] for r in sub])),
                "wall_clock_sec_mean": float(np.mean([r["wall_clock_sec"] for r in sub])),
            }

    report = {
        "experiment": "Stage_B_Equal_Budget_Ablation",
        "protocol": {
            "budget_real_env_steps": budget,
            "n_train_states": 12,
            "n_val_states": 6,
            "n_test_states": 24,
            "test_domain_perturbation": "±15% friction and ±15% object mass",
            "seeds": seeds,
            "pure_object_rewards_no_ee_distance_shaping": True,
        },
        "aggregated": aggregated,
        "per_seed_runs": raw_runs,
        "total_wall_clock_sec": round(sum(r["wall_clock_sec"] for r in raw_runs) / max_workers, 2),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Stage B SAVED] {len(raw_runs)}/36 runs in {out_path} (batch wall={time.time() - t0:.1f}s)")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--out", type=str, default="/tmp/SimRSI/results/stage_b_ablation.json")
    args = parser.parse_args()
    run_stage_b(out_path=args.out, only_task=args.task)
