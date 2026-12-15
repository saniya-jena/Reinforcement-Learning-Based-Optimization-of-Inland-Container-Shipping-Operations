"""Published constants and explicitly labelled implementation choices."""
from dataclasses import dataclass
import random
import numpy as np
import torch

PORTS, HORIZON, ACTIONS = 27, 120, 27
# The paper reports 3.92 h for its undisclosed matrix; it is the state scale.
URGENCY_THRESHOLD, SHIP_ARRIVAL_SCALE, PAPER_MAX_TRAVEL_HOURS = 48., 600., 3.92
INITIAL_ARRIVAL_MAX, DUE_MIN, DUE_MAX = 96, 24, 48
AGENT0_ENVIRONMENT_STEPS = 8_000_000
# Main-paper equation prints r_T = +nu*UC although its prose calls it a penalty.
# This literal sign is preserved rather than resolving an unpublished ambiguity.
TERMINAL_REWARD_LITERAL_SIGN = 1

@dataclass(frozen=True)
class RewardParameters:
    delta: float
    beta: float
    nu: float

AGENT1 = RewardParameters(1., 0., 10.)
AGENT0 = RewardParameters(1., 0., 0.)
AGENT2A = RewardParameters(1., .1, 10.)
AGENT2B = RewardParameters(10., .1, 10.)

@dataclass
class PPOConfig:
    # Supplementary Material, Table 3.
    gamma: float = .998
    gae_lambda: float = .95
    # Supplementary Table 3 reports alpha = 0.0003 (learning rate).
    learning_rate: float = 3e-4
    # These PPO implementation details are not specified in the paper.
    clip: float = .2
    epochs: int = 4
    rollout_steps: int = 512
    num_envs: int = 28
    minibatch_size: int = 64
    value_coef: float = .5
    entropy_coef: float = .01
    max_grad_norm: float = .5

def seed_everything(seed: int) -> None:
    """Seed process-level PRNGs; each environment additionally owns a RNG."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
