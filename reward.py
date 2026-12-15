"""Reward functions from Section 3.2.3 of the published paper.

The transition equation is implemented literally:
    r_t = delta * CD_t - beta * TC_t

The paper prints the terminal equation with a positive sign, but describes
nu as a penalty for undelivered late containers. This implementation follows
the prose and the optimization objective by applying a negative terminal
penalty. This is an explicit correction of the apparent sign inconsistency,
not a literal reproduction of the printed equation.
"""
from config import RewardParameters


def transition_reward(delivered_on_time, transportation_cost,
                      parameters: RewardParameters):
    """Reward on-time deliveries and penalize travel cost for this timestep."""
    return (parameters.delta * delivered_on_time
            - parameters.beta * transportation_cost)


def terminal_reward(undelivered_late, parameters: RewardParameters):
    """Penalize containers that remain undelivered and late at termination."""
    return -parameters.nu * undelivered_late
