"""Train/load a SimRSI skill policy and replay via interactive viewer or contact-sheet PNG."""

from __future__ import annotations

import argparse
import os

import torch

from dynamimic_rsi import RSIConversationalLoop, ReplayRenderer, make_env
from dynamimic_rsi.rsi_agent import DEFAULT_SKILLS, rollout_env
from dynamimic_rsi.shac_policy import SHACActor


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a SimRSI skill rollout.")
    parser.add_argument(
        "--skill",
        default="arm_push_puck",
        choices=sorted(DEFAULT_SKILLS.keys()),
        help="Skill name to train & replay.",
    )
    parser.add_argument(
        "--mode",
        default="contact_sheet",
        choices=("contact_sheet", "interactive"),
        help="Rendering mode (headless contact sheet PNG or interactive MuJoCo viewer).",
    )
    parser.add_argument("--out", default="", help="Output PNG path for contact_sheet mode.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = make_env(args.skill)
    spec = DEFAULT_SKILLS[args.skill]
    loop = RSIConversationalLoop(env, spec, seed=args.seed, lr_actor=spec.lr_actor, lr_critic=spec.lr_critic)
    rec = loop.run()
    print(f"[{args.skill}] verdict={rec.verdict} score={rec.baseline_score:.4f} -> {rec.final_score:.4f}")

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
    if args.mode == "interactive":
        renderer.launch_interactive(traj)
    else:
        out_path = args.out or f"/tmp/simrsi_{args.skill}.png"
        renderer.save_contact_sheet(traj, out_path, n_frames=6, title_prefix=args.skill[:8])
        print(f"Saved contact sheet: {out_path} (backend={renderer.backend}, bytes={os.path.getsize(out_path)})")


if __name__ == "__main__":
    main()
