"""Short-Horizon Actor-Critic (SHAC) for differentiable world-model policy optimization."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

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
    """Value function bootstrapping the truncated SHAC rollout horizon (zero-initialized terminal head)."""

    def __init__(self, obs_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.double()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs.to(dtype=torch.float64)).squeeze(-1)


class SHACTrainer:
    """Short-Horizon Actor-Critic trainer using truncated BPTT across mini-batches of initial states."""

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
        if q0.ndim == 1:
            q_batch = q0.unsqueeze(0)
            v_batch = v0.unsqueeze(0)
        else:
            q_batch = q0
            v_batch = v0
        batch_sz = q_batch.shape[0]

        actor_losses: List[float] = []
        critic_losses: List[float] = []
        returns: List[float] = []

        for _ in range(n_updates):
            for p_c in self.critic.parameters():
                p_c.requires_grad_(False)

            self.opt_actor.zero_grad()
            total_actor_loss = torch.zeros((), dtype=torch.float64)
            all_obs: List[torch.Tensor] = []
            all_targets: List[torch.Tensor] = []
            ep_rets = 0.0

            for b in range(batch_sz):
                q_end, v_end, rewards, obs_list = self.wm.rollout_trajectory(
                    q_batch[b].detach(),
                    v_batch[b].detach(),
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

                total_actor_loss = total_actor_loss - discounted[0] / batch_sz
                all_obs.extend([o.detach() for o in obs_list])
                all_targets.extend([g.detach() for g in discounted])
                ep_rets += float(sum(r.detach().item() for r in rewards)) / batch_sz

            total_actor_loss.backward()
            actor_gnorm = float(
                sum(float(torch.sum(p.grad * p.grad).item()) for p in self.actor.parameters() if p.grad is not None) ** 0.5
            )
            if actor_gnorm > 1e-10:
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=2.0)
                self.opt_actor.step()

            for p_c in self.critic.parameters():
                p_c.requires_grad_(True)

            if actor_gnorm > 1e-10:
                self.opt_critic.zero_grad()
                obs_mat = torch.stack(all_obs, dim=0)
                pred_v = self.critic(obs_mat)
                target_v = torch.stack(all_targets, dim=0)
                critic_loss = torch.nn.functional.mse_loss(pred_v, target_v)
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=2.0)
                self.opt_critic.step()
                critic_losses.append(float(critic_loss.detach().item()))
            else:
                critic_losses.append(0.0)

            actor_losses.append(float(total_actor_loss.detach().item()))
            returns.append(ep_rets)

        return {
            "actor_loss": sum(actor_losses) / len(actor_losses),
            "critic_loss": sum(critic_losses) / len(critic_losses),
            "wm_return": sum(returns) / len(returns),
        }
