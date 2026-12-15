"""Shared actor-critic PPO and trajectory-safe rollout records."""
from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from config import ACTIONS, PPOConfig

@dataclass
class RolloutRecord:
    environment_id: int; trajectory_id: tuple[int, ...]; timestep: int
    observation: np.ndarray; action: int; log_probability: float; value: float; reward: float
    terminated: bool; truncated: bool; next_value: float; discount: float; elapsed_hours: int

class ActorCritic(nn.Module):
    def __init__(self, state_dim):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(state_dim,128), nn.Tanh(), nn.Linear(128,64), nn.Tanh(), nn.Linear(64,32), nn.Tanh())
        self.policy = nn.Linear(32, ACTIONS); self.value = nn.Linear(32, 1)
    def forward(self, x):
        h = self.shared(x); return self.policy(h), self.value(h).squeeze(-1)

class PPOAgent:
    def __init__(self, state_dim, config=None, device='cpu'):
        self.state_dim, self.config, self.device = state_dim, PPOConfig() if config is None else config, torch.device(device)
        self.net = ActorCritic(state_dim).to(self.device)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=self.config.learning_rate)

    def choose(self, state):
        with torch.no_grad():
            logits, value = self.net(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)); distribution = Categorical(logits=logits); action = distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    def value(self, state):
        with torch.no_grad(): return float(self.net(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))[1].item())

    def _advantages(self, records):
        advantages = np.zeros(len(records), dtype=np.float32)
        by_trajectory = {}
        for index, record in enumerate(records): by_trajectory.setdefault(record.trajectory_id, []).append(index)
        for indices in by_trajectory.values():
            indices.sort(key=lambda i: records[i].timestep)
            gae = 0.
            for index in reversed(indices):
                record = records[index]
                boundary = record.terminated or record.truncated
                bootstrap = 0. if record.terminated else record.next_value
                delta = record.reward + record.discount * bootstrap - record.value
                # Records span one or more hourly transitions.  gamma is
                # therefore raised to their duration; rollout truncation
                # bootstraps but does not propagate GAE across buffers.
                # The published lambda belongs to the hourly MDP.  Aggregated
                # decision records therefore decay continuation by (gamma*λ)^τ.
                gae = delta + (0. if boundary else record.discount * self.config.gae_lambda ** record.elapsed_hours * gae)
                advantages[index] = gae
        return advantages

    def update(self, records):
        if not records: return
        advantages = self._advantages(records)
        returns = advantages + np.asarray([r.value for r in records], dtype=np.float32)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        states = torch.as_tensor(np.asarray([r.observation for r in records]), dtype=torch.float32, device=self.device)
        actions = torch.as_tensor([r.action for r in records], dtype=torch.long, device=self.device)
        old_log_probability = torch.as_tensor([r.log_probability for r in records], dtype=torch.float32, device=self.device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=self.device); returns_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        for _ in range(self.config.epochs):
            for indices in torch.randperm(len(records), device=self.device).split(self.config.minibatch_size):
                logits, values = self.net(states[indices]); distribution = Categorical(logits=logits)
                ratio = (distribution.log_prob(actions[indices]) - old_log_probability[indices]).exp()
                surrogate = torch.minimum(ratio * advantages_t[indices], torch.clamp(ratio, 1-self.config.clip, 1+self.config.clip) * advantages_t[indices]).mean()
                loss = -surrogate + self.config.value_coef * nn.functional.mse_loss(values, returns_t[indices]) - self.config.entropy_coef * distribution.entropy().mean()
                self.optim.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), self.config.max_grad_norm); self.optim.step()

    def save(self, path, *, agent_id=None, reward_parameters=None, seed=None, parent_checkpoint=None, training_steps=None):
        payload = {'schema_version': 2, 'model': self.net.state_dict(), 'optimizer': self.optim.state_dict(), 'ppo': asdict(self.config),
                   'architecture': {'state_dim': self.state_dim, 'actions': ACTIONS, 'hidden_layers': [128,64,32], 'activation': 'tanh'},
                   'metadata': {'agent_id': agent_id, 'reward_parameters': asdict(reward_parameters) if reward_parameters else None, 'seed': seed, 'parent_checkpoint': parent_checkpoint, 'training_steps': training_steps}}
        torch.save(payload, path)

    def load(self, path, *, load_optimizer=False):
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if 'model' not in payload: raise ValueError('checkpoint lacks model state')
        architecture = payload.get('architecture')
        if architecture and (architecture.get('state_dim') != self.state_dim or architecture.get('actions') != ACTIONS): raise ValueError('checkpoint architecture is incompatible')
        self.net.load_state_dict(payload['model'])
        if load_optimizer and 'optimizer' in payload: self.optim.load_state_dict(payload['optimizer'])
        return payload.get('metadata', {})
