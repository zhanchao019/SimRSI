"""Short-Horizon Actor-Critic (SHAC) for differentiable world-model policy optimization."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .dynamimic_wm import DynaMimicWorldModel


class SHACActor(nn.Module):
    """Smooth MLP policy mapping observations to bounded actuator commands."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 64,
        ctrl_low: Optional[torch.Tensor] = None,
        ctrl_high: Optional[torch.Tensor] = None,
        default_ctrl: Optional[torch.Tensor] = None,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, act_dim),
        )
        # Small final layer init so baseline/initial policies start near default_ctrl.
        nn.init.uniform_(self.net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-1].bias)

        if ctrl_low is None:
            ctrl_low = -torch.ones(act_dim, dtype=torch.float64)
        if ctrl_high is None:
            ctrl_high = torch.ones(act_dim, dtype=torch.float64)
        if default_ctrl is None:
            default_ctrl = 0.5 * (ctrl_low + ctrl_high)

        self.register_buffer("ctrl_low", ctrl_low.to(dtype=torch.float64))
        self.register_buffer("ctrl_high", ctrl_high.to(dtype=torch.float64))
        self.register_buffer("default_ctrl", default_ctrl.to(dtype=torch.float64))
        self.register_buffer("ctrl_half", 0.5 * (self.ctrl_high - self.ctrl_low) * float(residual_scale))
        self.double()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.to(dtype=torch.float64)
        delta = torch.tanh(self.net(x)) * self.ctrl_half
        u = self.default_ctrl + delta
        return torch.max(torch.min(u, self.ctrl_high), self.ctrl_low)


class SHACCritic(nn.Module):
    """Value function bootstrapping the truncated SHAC rollout horizon."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.double()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.to(dtype=torch.float64)).squeeze(-1)


class SHACTrainer:
    """Short-Horizon Actor-Critic trainer using truncated BPTT through DynaMimicWorldModel."""

    def __init__(
        self,
        wm: DynaMimicWorldModel,
        actor: SHACActor,
        critic: SHACCritic,
        lr_actor: float = 3e-3,
        lr_critic: float = 3e-3,
        gamma: float = 0.99,
        horizon: int = 12,
    ) -> None:
        self.wm = wm
        self.actor = actor
        self.critic = critic
        self.gamma = float(gamma)
        self.horizon = int(horizon)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

    def train_epoch(
        self,
        q0: torch.Tensor,
        v0: torch.Tensor,
        obs_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        state_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]],
        reward_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
        n_updates: int = 4,
    ) -> Dict[str, float]:
        actor_losses: List[float] = []
        critic_losses: List[float] = []
        returns: List[float] = []

        for _ in range(n_updates):
            self.opt_actor.zero_grad()
            q_end, v_end, rewards, obs_list = self.wm.rollout_trajectory(
                q0.detach(),
                v0.detach(),
                self.actor,
                obs_fn,
                state_fn,
                reward_fn,
                horizon=self.horizon,
            )
            obs_end = obs_fn(q_end, v_end)
            val_end = self.critic(obs_end.unsqueeze(0)).squeeze(0)

            ret = val_end
            discounted: List[torch.Tensor] = []
            for r in reversed(rewards):
                ret = r + self.gamma * ret
                discounted.append(ret)
            discounted.reverse()

            actor_loss = -discounted[0]
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
            self.opt_actor.step()

            # Critic TD target update on detached returns
            self.opt_critic.zero_grad()
            obs_batch = torch.stack([o.detach() for o in obs_list], dim=0)
            pred_v = self.critic(obs_batch)
            target_v = torch.stack([g.detach() for g in discounted], dim=0)
            critic_loss = torch.nn.functional.mse_loss(pred_v, target_v)
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=2.0)
            self.opt_critic.step()

            actor_losses.append(float(actor_loss.detach().item()))
            critic_losses.append(float(critic_loss.detach().item()))
            returns.append(float(sum(r.detach().item() for r in rewards)))

        return {
            "actor_loss": sum(actor_losses) / len(actor_losses),
            "critic_loss": sum(critic_losses) / len(critic_losses),
            "wm_return": sum(returns) / len(returns),
        }
