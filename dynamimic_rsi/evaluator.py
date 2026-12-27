"""Strict Oracle Task Evaluator & Counterexample Predicate Guards (SimRSI v0.3.0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple


@dataclass
class OracleEvalResult:
    task: str
    constraint_ok: bool
    success: bool
    oracle_score: float
    target_error: float
    contact_impulse: float
    reason: str

    @property
    def selection_key(self) -> Tuple[int, int, float]:
        """Lexicographic ranking key: constraint_ok > success > oracle_score."""
        return (int(self.constraint_ok), int(self.success), float(self.oracle_score))


def evaluate_oracle_task(
    task: str, m_init: Dict[str, Any], m_final: Dict[str, Any]
) -> OracleEvalResult:
    """Evaluate strict physical success predicates & constraint invariants on ground-truth metrics."""
    finite_ok = bool(m_final.get("finite_ok", True))

    if task in ("arm_push_puck", "arm_low_friction_narrow_stop"):
        dist = float(m_final["puck_goal_dist"])
        speed = float(m_final.get("puck_speed", 0.0))
        impulse = float(m_final.get("ee_puck_impulse", 0.0))
        puck_z = float(m_final.get("puck_z", m_final.get("puck_pos", [0, 0, 0.025])[2]))
        constraint_ok = finite_ok and (0.010 <= puck_z <= 0.090)

        tol_dist = 0.038 if task == "arm_low_friction_narrow_stop" else 0.050
        tol_speed = 0.065 if task == "arm_low_friction_narrow_stop" else 0.080
        min_imp = 0.030 if task == "arm_low_friction_narrow_stop" else 0.050

        success = (
            constraint_ok
            and (dist <= tol_dist)
            and (speed <= tol_speed)
            and (impulse >= min_imp)
        )
        score = -10.0 * dist - 0.8 * speed - (0.40 if impulse < min_imp else 0.0)
        if not constraint_ok:
            score -= 10.0
        reason = (
            f"dist={dist:.4f}m (<={tol_dist}), speed={speed:.4f}m/s (<={tol_speed}), "
            f"imp={impulse:.3f}Ns (>={min_imp}), ok={constraint_ok}"
        )
        return OracleEvalResult(
            task=task,
            constraint_ok=constraint_ok,
            success=success,
            oracle_score=score,
            target_error=dist,
            contact_impulse=impulse,
            reason=reason,
        )

    if task == "arm_slide_drawer_open":
        signed_open = float(m_final.get("drawer_open_disp", m_final.get("drawer_pos", 0.0)))
        speed = abs(float(m_final.get("drawer_vel", 0.0)))
        impulse = float(m_final.get("ee_drawer_impulse", 0.0))
        constraint_ok = finite_ok and (-0.06 <= signed_open <= 0.18)
        success = constraint_ok and (signed_open >= 0.060) and (impulse >= 0.050)
        target_err = max(0.0, 0.060 - signed_open)
        score = 15.0 * signed_open - 0.2 * speed - (0.50 if impulse < 0.050 else 0.0)
        if not constraint_ok:
            score -= 10.0
        return OracleEvalResult(
            task=task,
            constraint_ok=constraint_ok,
            success=success,
            oracle_score=score,
            target_error=target_err,
            contact_impulse=impulse,
            reason=f"signed_open={signed_open:.4f}m (>=+0.060), imp={impulse:.3f}Ns (>=0.05)",
        )

    if task == "humanoid_walk_and_touch_box":
        h = float(m_final["pelvis_height"])
        up = float(m_final["upright_z"])
        box_dist = float(m_final.get("hand_box_dist", m_final.get("dist_to_box", 1.0)))
        box_imp = float(m_final.get("box_contact_impulse", 0.0))
        ncon = int(m_final.get("ncon", 0))
        constraint_ok = finite_ok and (h >= 0.62) and (up >= 0.75)
        success = constraint_ok and (ncon > 0) and (box_imp >= 0.050) and (box_dist <= 0.150)
        score = (-4.0 * box_dist + (0.5 if box_imp >= 0.050 else -0.5) + 0.5 * up) if constraint_ok else (-10.0 + h + up)
        return OracleEvalResult(
            task=task,
            constraint_ok=constraint_ok,
            success=success,
            oracle_score=score,
            target_error=box_dist,
            contact_impulse=box_imp,
            reason=f"h={h:.3f}, up={up:.3f}, box_dist={box_dist:.3f}, box_imp={box_imp:.3f}, ncon={ncon}",
        )

    if task in ("g1_stand_balance_and_lean", "g1_reach_higher_target"):
        h = float(m_final["pelvis_height"])
        up = float(m_final["upright_z"])
        hand_dist = float(m_final["hand_target_dist"])
        init_dist = float(m_init["hand_target_dist"])
        constraint_ok = finite_ok and (h >= 0.68) and (up >= 0.92)
        success = constraint_ok and (hand_dist <= init_dist - 0.025)
        score = ((init_dist - hand_dist) + 0.2 * (up - 0.92)) if constraint_ok else (-10.0 + h + up)
        return OracleEvalResult(
            task=task,
            constraint_ok=constraint_ok,
            success=success,
            oracle_score=score,
            target_error=hand_dist,
            contact_impulse=0.0,
            reason=f"h={h:.3f} (>=0.68), up={up:.3f} (>=0.92), hand_dist={hand_dist:.4f}",
        )

    if task == "humanoid_crouch_to_stand_recovery":
        h = float(m_final["pelvis_height"])
        up = float(m_final["upright_z"])
        constraint_ok = finite_ok and (h >= 0.58) and (up >= 0.80)
        success = constraint_ok and (h >= 0.66) and (up >= 0.90)
        score = (2.0 * h + up) if constraint_ok else (-10.0 + h + up)
        return OracleEvalResult(
            task=task,
            constraint_ok=constraint_ok,
            success=success,
            oracle_score=score,
            target_error=max(0.0, 0.68 - h),
            contact_impulse=0.0,
            reason=f"h={h:.3f}, up={up:.3f}",
        )

    if task == "franka_home_reach_target":
        dist = float(m_final["ee_target_dist"])
        constraint_ok = finite_ok
        success = constraint_ok and (dist <= 0.16)
        return OracleEvalResult(
            task=task,
            constraint_ok=constraint_ok,
            success=success,
            oracle_score=-dist,
            target_error=dist,
            contact_impulse=0.0,
            reason=f"ee_target_dist={dist:.4f}",
        )

    raise ValueError(f"Unknown oracle task: {task!r}")
