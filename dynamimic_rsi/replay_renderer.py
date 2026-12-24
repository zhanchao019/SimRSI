"""Interactive viewer & headless offscreen contact-sheet renderer with software fallback."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np
from PIL import Image, ImageDraw


class ReplayRenderer:
    """Renders MuJoCo trajectories via interactive viewer, offscreen GL, or PIL software projection."""

    def __init__(self, model: mujoco.MjModel, width: int = 360, height: int = 270) -> None:
        self.model = model
        self.width = int(width)
        self.height = int(height)
        self.data = mujoco.MjData(model)
        self.backend = self._probe_gl_backend()

    def _probe_gl_backend(self) -> str:
        """Probe whether headless MuJoCo GL rendering works; else fall back to software PIL."""
        import ctypes.util

        candidates = []
        if os.environ.get("MUJOCO_GL") == "egl" or ctypes.util.find_library("EGL"):
            candidates.append("egl")
        if os.environ.get("MUJOCO_GL") == "osmesa" or ctypes.util.find_library("OSMesa"):
            candidates.append("osmesa")
        if os.environ.get("DISPLAY"):
            candidates.append("glfw")

        for env_val in candidates:
            try:
                old = os.environ.get("MUJOCO_GL")
                os.environ["MUJOCO_GL"] = env_val
                r = mujoco.Renderer(self.model, height=self.height, width=self.width)
                r.close()
                return f"mujoco:{env_val}"
            except Exception:
                if old is None:
                    os.environ.pop("MUJOCO_GL", None)
                else:
                    os.environ["MUJOCO_GL"] = old
        return "software_pil"

    def launch_interactive(
        self, trajectory: Sequence[Tuple[np.ndarray, np.ndarray]], fps: float = 30.0
    ) -> None:
        """Open interactive MuJoCo passive viewer to replay a trajectory (desktop environments)."""
        import time
        import mujoco.viewer

        dt = 1.0 / max(1.0, fps)
        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            for qpos, qvel in trajectory:
                if not viewer.is_running():
                    break
                self.data.qpos[:] = qpos
                self.data.qvel[:] = qvel
                mujoco.mj_forward(self.model, self.data)
                viewer.sync()
                time.sleep(dt)

    def _render_frame_software(
        self, qpos: np.ndarray, qvel: np.ndarray, title: str = ""
    ) -> Image.Image:
        """Deterministic 3D orthographic wireframe/body projection using PIL (always works headless)."""
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

        img = Image.new("RGB", (self.width, self.height), (24, 28, 36))
        draw = ImageDraw.Draw(img)

        # Gather body positions for dynamic framing in XZ plane (side view).
        pts = np.array([self.data.xpos[b] for b in range(1, self.model.nbody)], dtype=np.float64)
        if len(pts) == 0:
            return img
        xs, zs = pts[:, 0], pts[:, 2]
        cx = 0.5 * (xs.min() + xs.max())
        cz = 0.5 * (zs.min() + zs.max())
        span = max(0.8, xs.max() - xs.min(), zs.max() - zs.min()) * 1.35

        def proj(p: np.ndarray) -> Tuple[int, int]:
            u = int(self.width * 0.5 + ((p[0] - cx) / span) * (self.width * 0.85))
            v = int(self.height * 0.55 - ((p[2] - cz) / span) * (self.height * 0.80))
            return u, v

        # Draw ground line z=0
        g0 = proj(np.array([cx - span, 0.0, 0.0]))
        g1 = proj(np.array([cx + span, 0.0, 0.0]))
        draw.line([g0, g1], fill=(95, 110, 125), width=2)

        # Draw kinematic tree links
        for b in range(1, self.model.nbody):
            par = int(self.model.body_parentid[b])
            if par > 0:
                draw.line([proj(self.data.xpos[par]), proj(self.data.xpos[b])], fill=(100, 190, 245), width=3)

        # Draw bodies as colored circles
        for b in range(1, self.model.nbody):
            u, v = proj(self.data.xpos[b])
            r = 5 if b < self.model.nbody - 1 else 6
            color = (240, 145, 70) if b == self.model.nbody - 1 else (180, 220, 255)
            draw.ellipse([u - r, v - r, u + r, v + r], fill=color, outline=(255, 255, 255))

        # Draw sites
        for s in range(self.model.nsite):
            u, v = proj(self.data.site_xpos[s])
            draw.rectangle([u - 4, v - 4, u + 4, v + 4], fill=(80, 230, 120))

        if title:
            draw.text((8, 8), title, fill=(235, 240, 248))
        return img

    def save_contact_sheet(
        self,
        trajectory: Sequence[Tuple[np.ndarray, np.ndarray]],
        out_path: str,
        n_frames: int = 6,
        title_prefix: str = "step",
    ) -> str:
        """Export an N-frame contact sheet PNG using GL backend if available, else software PIL."""
        if not trajectory:
            raise ValueError("Empty trajectory cannot be rendered.")
        indices = np.linspace(0, len(trajectory) - 1, min(n_frames, len(trajectory)), dtype=int)
        frames: List[Image.Image] = []

        if self.backend.startswith("mujoco:"):
            renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            try:
                for idx in indices:
                    qpos, qvel = trajectory[idx]
                    self.data.qpos[:] = qpos
                    self.data.qvel[:] = qvel
                    mujoco.mj_forward(self.model, self.data)
                    renderer.update_scene(self.data)
                    arr = renderer.render()
                    img = Image.fromarray(arr)
                    draw = ImageDraw.Draw(img)
                    draw.text((8, 8), f"{title_prefix}={idx}", fill=(255, 255, 255))
                    frames.append(img)
            finally:
                renderer.close()
        else:
            for idx in indices:
                qpos, qvel = trajectory[idx]
                frames.append(self._render_frame_software(qpos, qvel, title=f"{title_prefix}={idx}"))

        cols = min(3, len(frames))
        rows = (len(frames) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * self.width, rows * self.height), (16, 18, 22))
        for i, fr in enumerate(frames):
            r, c = divmod(i, cols)
            sheet.paste(fr, (c * self.width, r * self.height))
        sheet.save(out_path)
        return out_path
