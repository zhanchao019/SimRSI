# SimRSI v0.3.0: Counterexample-Guided Differentiable Contact Surrogate & Precondition-Aware Skill Chaining

SimRSI v0.3.0 studies a focused scientific question in simulation-based robot policy learning:
> **How can a low-cost differentiable rigid-body + pairwise-contact surrogate accelerate short-horizon policy learning on contact-rich manipulation tasks, calibrate misspecified contact/friction priors from ground-truth MuJoCo counterexamples, and safely chain versioned skills under strict physical acceptance gates?**

### Scope & Honest Boundaries
- **What this repository proves**:
  1. Exact `float64` analytical rigid-body kinematics/dynamics (`CRBA`, `RNEA`, body/site Jacobians, fixed tendons, PD actuator forces) matching MuJoCo 4.2.0 (`< 1e-13` max component error across custom arm/humanoid, Franka Emika Panda, and 29-DoF Unitree G1) **plus** differentiable pairwise action-reaction robot-object contact (`sphere-cylinder`, `sphere-capsule`, `body-plane` with Newton's 3rd Law projection $\tau = J_B^\top F_{A\to B} - J_A^\top F_{A\to B}$).
  2. Counterexample-Guided World-Model Refinement (`CEG-WM + SHAC`): mining high-discrepancy transitions from ground-truth MuJoCo rollouts to calibrate contact stiffness/damping/friction $(k_p, k_d, \mu)$, residual contact-cone corrections, and tabletop sliding drag (`object_drag_delta`), evaluated on held-out out-of-distribution (`±15%` friction & mass) test states under an identical real-MuJoCo simulation step budget.
  3. Unmodifiable ground-truth `OracleEvalResult` acceptance gates (`constraint_ok > success > oracle_score`), process-isolated `RLIMIT` AST reward sandboxing, full training state rollback (`actor`, `critic`, and Adam momentum buffers), and precondition-aware zero-shot skill reuse across both forward (`A -> B`) and reversed (`B -> A`) task orderings.
- **What this repository does NOT claim**:
  - It is **not** a general-purpose differentiable replacement for arbitrary MuJoCo `mj_step` mesh/convex-hull constraint solvers.
  - It is **not** open-ended LLM curriculum invention or autonomous unrestricted RSI.
  - MuJoCo 4.2.0 serves strictly as the **ground-truth software reference simulator**, not physical hardware (`sim-to-real` transfer is out of scope).

## Architecture Overview (`dynamimic_rsi/`)

| Module | Function in v0.3.0 |
| :--- | :--- |
| `kinematics_crba.py` | Differentiable PyTorch `float64` FK, `CRBA` mass matrix $M(q)$, `RNEA` bias forces, point/body Jacobians, fixed tendons, and actuator torques parsed from `MjModel`. |
| `pairwise_contact.py` | Analytical differentiable pairwise signed-distance geometry (`ee` sphere $\leftrightarrow$ `puck` cylinder, `ee` sphere $\leftrightarrow$ `drawer` U-handle capsules, `puck` $\leftrightarrow$ `table` plane), `LearnableContactLaw`, smooth bounded sliding drag `object_drag_delta`, and Newton's 3rd Law generalized force projection. |
| `dynamimic_wm.py` | 4-substep semi-implicit Cholesky world model (`dt=0.02s`) + `fit_on_counterexamples()` calibrating contact & drag parameters against real MuJoCo transitions. |
| `evaluator.py` | Unmodifiable ground-truth `OracleEvalResult` predicates enforcing physical contact impulse (`>= 0.03–0.05 N·s`), signed drawer opening (`>= +0.060 m`), terminal braking speed, and lexicographic posture safety. |
| `sandbox.py` | Static AST whitelist + `subprocess.run` (`RLIMIT_CPU=3s`, `RLIMIT_FSIZE=0`) isolated autograd verifier rejecting imports, dunder access, infinite loops, `NaN`s, and zero-gradient step functions. |
| `shac_policy.py` | Mini-batch Short-Horizon Actor-Critic with zero-initialized critic head and causal-gradient norm guard eliminating spurious critic-drift updates when physical gradients vanish. |
| `rsi_agent.py` | Counterexample-guided surrogate + policy refinement loop with full state rollback (`actor`, `critic`, `opt_actor`, `opt_critic`), empirical initiation-set `precondition_bounds`, and persistent versioned `SkillLibrary`. |
| `skill_chainer.py` | Continuous `FullSimState` (`time`, `qpos`, `qvel`, `act`, `ctrl`, `qacc_warmstart`) multi-skill executor with a 4-waypoint collision-free closed-loop PD precondition transition bridge. |

## Empirical Results (Raw Logs in `results/*.json`)

### Stage A: Multi-Step Contact Rollout Parity & Causal Finite-Difference Gradient Audit (`results/stage_a_contact_audit.json`)
Evaluated across 20 randomized states per regime (`non_contact`, `contact_onset`, `sustained_contact`), comparing 5-step central finite-difference Jacobians $\partial q_{\text{obj}, 5} / \partial u$ in ground-truth MuJoCo 4.2.0 against PyTorch autograd through the surrogate:

| Task & Regime | Surrogate Variant | $H=1$ Mean Err (m) | $H=5$ Mean / P95 Err (m) | $H=10$ Mean Err (m) | Autograd $\|\nabla_u q_{\text{obj}}\|$ | Cosine Sim vs MuJoCo FD |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `arm_push_puck` (`contact_onset`) | `v0.2` Floor-Only | 0.01196 | 0.05430 / 0.05977 | 0.06779 | **0.00000** | **0.0000** |
| `arm_push_puck` (`contact_onset`) | `v0.3` Mismatched Prior | 0.00884 | 0.03627 / 0.04067 | 0.04747 | 0.04184 | 0.9230 |
| `arm_push_puck` (`contact_onset`) | `v0.3` CEG-Calibrated | **0.00117** | **0.01754 / 0.02403** | **0.02947** | **0.04373** | **0.9944** |
| `arm_push_puck` (`sustained_contact`) | `v0.2` Floor-Only | 0.01249 | 0.05984 / 0.06723 | 0.08021 | **0.00000** | **0.0000** |
| `arm_push_puck` (`sustained_contact`) | `v0.3` Mismatched Prior | 0.01001 | 0.05119 / 0.05951 | 0.07116 | 0.00990 | 0.5577 |
| `arm_push_puck` (`sustained_contact`) | `v0.3` CEG-Calibrated | **0.00102** | **0.00807 / 0.01897** | **0.01671** | **0.03562** | **0.8908** |
| `arm_slide_drawer_open` (`contact_onset`) | `v0.2` Floor-Only | 0.00090 | 0.02304 / 0.02773 | 0.05066 | **0.00000** | **0.0000** |
| `arm_slide_drawer_open` (`contact_onset`) | `v0.3` Mismatched Prior | 0.00091 | 0.01544 / 0.01858 | 0.02883 | 0.07623 | 0.6077 |
| `arm_slide_drawer_open` (`contact_onset`) | `v0.3` CEG-Calibrated | 0.00116 | **0.00414 / 0.00865** | **0.00740** | **0.14203** | **0.6194** |
| `arm_slide_drawer_open` (`sustained_contact`) | `v0.2` Floor-Only | 0.00126 | 0.02245 / 0.02874 | 0.04927 | **0.00000** | **0.0000** |
| `arm_slide_drawer_open` (`sustained_contact`) | `v0.3` Mismatched Prior | 0.00147 | 0.01622 / 0.02362 | 0.03173 | 0.07326 | 0.8479 |
| `arm_slide_drawer_open` (`sustained_contact`) | `v0.3` CEG-Calibrated | 0.00213 | **0.00566 / 0.01196** | **0.01441** | **0.13800** | **0.8648** |

### Stage B: Equal-Budget Multi-Seed Ablation on Held-Out OOD `D_test` (`results/stage_b_ablation.json`)
3 seeds (`[0, 1, 2]`), strictly separated $\mathcal{D}_{\text{train}}$ ($N=12$), $\mathcal{D}_{\text{val}}$ ($N=6$), and blind OOD $\mathcal{D}_{\text{test}}$ ($N=24$ with $\pm 15\%$ friction & mass perturbations), identical real-MuJoCo budget ($\le 1275$ steps), and **pure object-state rewards** (zero `-ee_puck_dist` / `-ee_handle_dist` shaping cheats):

| Task | Method | Real MuJoCo Steps | Blind OOD Test Success (%) | Final Target Error (m) | Contact Impulse (N·s) | 1-Step WM Object MSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `arm_push_puck` | `mujo_model_free_pg` | 1260 | $0.0 \pm 0.0\%$ | $0.0779 \pm 0.0040$ | 0.604 | — |
| `arm_push_puck` | `shac_v02_no_pair_contact` | 1260 | $0.0 \pm 0.0\%$ | $0.0877 \pm 0.0000$ | 0.000 | $2.84 \times 10^{-26}$ |
| `arm_push_puck` | `shac_fixed_mismatched_surrogate` | 1260 | $93.1 \pm 9.8\%$ | $0.0310 \pm 0.0063$ | 0.650 | $5.81 \times 10^{-6}$ |
| `arm_push_puck` | **`ceg_wm_shac_ours`** | 1275 | **$95.8 \pm 3.4\%$** | **$0.0216 \pm 0.0033$** | 0.550 | **$5.66 \times 10^{-7}$** |
| `arm_slide_drawer_open` | `mujo_model_free_pg` | 1260 | $66.7 \pm 47.1\%$ | $0.0065 \pm 0.0092$ | 1.563 | — |
| `arm_slide_drawer_open` | `shac_v02_no_pair_contact` | 1260 | $0.0 \pm 0.0\%$ | $0.0533 \pm 0.0001$ | 0.005 | $1.27 \times 10^{-8}$ |
| `arm_slide_drawer_open` | `shac_fixed_mismatched_surrogate` | 1260 | $100.0 \pm 0.0\%$ | $0.0000 \pm 0.0000$ | 13.924 | $6.02 \times 10^{-6}$ |
| `arm_slide_drawer_open` | **`ceg_wm_shac_ours`** | 1275 | **$100.0 \pm 0.0\%$** | **$0.0000 \pm 0.0000$** | 16.517 | $7.01 \times 10^{-6}$ |
| `arm_low_friction_narrow_stop` | `mujo_model_free_pg` | 1260 | $0.0 \pm 0.0\%$ | $0.0831 \pm 0.0064$ | 0.017 | — |
| `arm_low_friction_narrow_stop` | `shac_v02_no_pair_contact` | 1260 | $0.0 \pm 0.0\%$ | $0.0877 \pm 0.0000$ | 0.000 | $3.16 \times 10^{-19}$ |
| `arm_low_friction_narrow_stop` | `shac_fixed_mismatched_surrogate` | 1260 | $0.0 \pm 0.0\%$ | $0.0969 \pm 0.0130$ | 0.059 | $2.62 \times 10^{-6}$ |
| `arm_low_friction_narrow_stop` | **`ceg_wm_shac_ours`** | 1275 | **$41.7 \pm 20.7\%$** (up to $70.8\%$) | **$0.0457 \pm 0.0070$** | **0.075** | **$5.62 \times 10^{-7}$** |

### Stage C: Zero-Shot Skill Reuse, Order Reversal & Regression Guard (`results/stage_c_skill_reuse.json`)
Continuous `FullSimState` multi-stage execution across $N=20$ held-out test episodes (`0` extra policy training steps for zero-shot methods):

| Chaining Mode & Sequence | Extra Policy Training Steps | Mean Bridge Steps | Stage 1 Success | Stage 2 Success | Both Stages Success |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Naive Zero-Shot (`A -> B`, no bridge) | 0 | 0.0 | 100.0% | 0.0% | **0.0%** |
| **Precondition-Bridged (`A -> B`, Ours)** | **0** | 69.8 | **100.0%** | **100.0%** | **100.0%** |
| Naive Zero-Shot (`B -> A`, reversed, no bridge) | 0 | 0.0 | 100.0% | 0.0% | **0.0%** |
| **Precondition-Bridged (`B -> A`, reversed, Ours)** | **0** | 56.3 | **100.0%** | **100.0%** | **100.0%** |
| Low-Budget Scratch Retrain (`A -> B`, unbridged) | 225 | 0.0 | 100.0% | 0.0% | **0.0%** |

- **Versioned `SkillLibrary` Commit Guard**:
  - Corrupted checkpoint injection: **100% Blocked** (`REJECTED_CORRUPT_WEIGHTS:ctrl_half`).
  - Unreachable locked-drawer regressed policy injection: **100% Blocked** (`REJECTED_REGRESSION: cand=(1.0, 0.0, 0.0150) <= incumbent_v1=(1.0, 1.0, 2.3308)`).
  - Post-attack `B -> A` chained success rate: **100.0%** (`0.0%` performance degradation).

## Reproducing Everything

```bash
pip install -r requirements-lock.txt
python3 run_all_experiments.py
```

## Manuscript Draft (`paper/`)

- `paper/SimRSI_v0.3.0_Paper_Draft.tex`: LaTeX manuscript covering Problem Scope, Method (Pairwise Action-Reaction Surrogate, CEG-WM Calibration, Strict Oracle & Sandbox, Precondition Bridge), Stage A/B/C Empirical Tables, and Limitations.
- `paper/SimRSI_v0.3.0_Paper_Draft.pdf`: Compiled two-column PDF manuscript.
