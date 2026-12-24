# SimRSI (DynaMimic-RSI)

A pure-PyTorch differentiable rigid-body world model, exact MuJoCo-parity CRBA/RNEA/Jacobians/actuator model, Short-Horizon Actor-Critic (SHAC), conversational Recursive Self-Improvement (RSI) loop with elitist non-regression gating, and autonomous continuous multi-skill chaining.

## Key Features
- **Exact Differentiable Rigid-Body Dynamics (`dynamimic_rsi/kinematics_crba.py`)**: Extracted directly from any `mujoco.MjModel` (including custom models and real `google-deepmind/mujoco_menagerie` `franka_emika_panda` and `unitree_g1`). Handles free joints (including MuJoCo's world-frame linear velocity convention), fixed tendons (`split`), affine PD position servos (`biastype=1`), and force clipping.
- **Float64 Parity vs MuJoCo `4.2.0`**:
  - `arm` (`nq=12 nv=11 nu=4`): `|M|=1.388e-17`, `|bias|=8.882e-16`, `|act|=0.000e+00`, `|Jp|=0.000e+00`, `|Jr|=0.000e+00`
  - `humanoid` (`nq=12 nv=11 nu=5`): `|M|=3.553e-15`, `|bias|=2.842e-14`, `|act|=0.000e+00`, `|Jp|=0.000e+00`, `|Jr|=0.000e+00`
  - `franka_emika_panda` (`nq=9 nv=9 nu=8`): `|M|=8.882e-15`, `|bias|=8.171e-14`, `|act|=0.000e+00`, `|Jp|=1.776e-15`, `|Jr|=4.552e-15`
  - `unitree_g1` (`nq=36 nv=35 nu=29`): `|M|=7.105e-15`, `|bias|=8.882e-15`, `|act|=0.000e+00`, `|Jp|=1.665e-16`, `|Jr|=4.996e-16`
- **Differentiable World Model & Safe Reward Sandbox (`dynamimic_rsi/dynamimic_wm.py`)**: Two-substep implicit Euler integration with diagonal PD servo stabilization (`h * damp + h^2 * kp`) and smooth softplus/tanh Coulomb contact cone.
- **SHAC & Elitist RSI Loop (`shac_policy.py`, `rsi_agent.py`)**: Residual MLP policies around `default_ctrl`, truncated BPTT through the world model, and non-regression rollback gating against real MuJoCo rollouts.
- **Autonomous Multi-Skill Chaining (`skill_chainer.py`)**: Chains sequential skills without hard-resetting `(qpos, qvel)` between stages (`arm`: push puck -> slide drawer open; `unitree_g1`: stand reach -> reach higher target).
- **Replay & Contact-Sheet Renderer (`replay_renderer.py`, `replay_checkpoints.py`)**: Supports interactive `mujoco.viewer.launch_passive`, offscreen GL (`egl`/`osmesa`), and a headless `software_pil` orthographic wireframe fallback.

## Quickstart
```bash
pip install -e .
python3 -m unittest dynamimic_rsi.tests.test_all -v
python3 -m dynamimic_rsi.run_demo
python3 replay_checkpoints.py --skill franka_home_reach_target --mode contact_sheet
```

> Note: Real Menagerie tests expect `franka_emika_panda` and `unitree_g1` under `/tmp/menagerie/` (sparse-cloned from `https://github.com/google-deepmind/mujoco_menagerie.git`).
