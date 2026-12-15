"""Evaluate trained policies on the paper's nine scenarios.

The paper reports 20 randomized episodes per scenario. Reported percentages
are computed per episode and then averaged, rather than dividing pooled mean
counts (which weights episodes with more generated containers more heavily).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from config import AGENT0, AGENT1, AGENT2A, AGENT2B
from data_loader import CaseData
from environment import InlandContainerEnv
from ppo_agent import PPOAgent


SCENARIOS = tuple(
    (initial, rate)
    for initial in (1000, 3000, 5000)
    for rate in (0.5, 1.0, 2.0)
)
EPISODES_PER_SCENARIO = 20
REWARDS = {"0": AGENT0, "1": AGENT1, "2a": AGENT2A, "2b": AGENT2B}


def aggregate(episodes):
    """Aggregate episode-level metrics in the same way as the paper."""
    if not episodes:
        raise ValueError("cannot aggregate an empty episode collection")

    def mean(key):
        return float(np.mean([episode[key] for episode in episodes]))

    late_counts = [
        episode["late_delivered"] + episode["undelivered_late"]
        for episode in episodes
    ]
    late_percentages = [
        100.0 * late / episode["generated_containers"]
        if episode["generated_containers"] else 0.0
        for late, episode in zip(late_counts, episodes)
    ]
    delivered_percentages = [
        100.0 * episode["delivered_containers"] / episode["generated_containers"]
        if episode["generated_containers"] else 0.0
        for episode in episodes
    ]

    relocations = mean("relocations")
    result = {
        key: mean(key)
        for key in (
            "generated_containers",
            "delivered_containers",
            "late_delivered",
            "undelivered_late",
            "average_lateness",
            "transportation_cost",
            "average_capacity_utilization",
            "relocations",
        )
    }
    result.update({
        "delivered_percentage": float(np.mean(delivered_percentages)),
        "late_percentage": float(np.mean(late_percentages)),
        "cost_per_relocation": (
            result["transportation_cost"] / relocations if relocations else 0.0
        ),
        "transportation_cost_std": float(np.std(
            [episode["transportation_cost"] for episode in episodes], ddof=0
        )),
        "late_containers_std": float(np.std(late_counts, ddof=0)),
    })
    return result


def run_scenarios(case, checkpoint, agent_id, seed=0):
    """Evaluate one trained RL agent on all nine published scenarios.

    Agent 1/2a/2b are evaluated with the full fleet, as described in the
    paper, even though their training environment contains a single ship.
    """
    if agent_id not in REWARDS:
        raise ValueError(f"unknown agent_id {agent_id!r}")

    agent = PPOAgent(270)
    metadata = agent.load(checkpoint)
    saved_agent_id = metadata.get("agent_id")
    if saved_agent_id is not None and saved_agent_id != f"agent{agent_id}":
        raise ValueError(
            f"checkpoint identifies itself as {saved_agent_id!r}, "
            f"but --agent {agent_id!r} was requested"
        )

    all_results = {}
    for scenario_index, (initial, rate) in enumerate(SCENARIOS):
        episodes = []
        for episode_index in range(EPISODES_PER_SCENARIO):
            # Independent reproducible episode seeds, unique across scenarios.
            episode_seed = seed + scenario_index * EPISODES_PER_SCENARIO + episode_index
            env = InlandContainerEnv(
                case, rate, initial, REWARDS[agent_id],
                single_ship=False, seed=episode_seed,
            )
            env.reset()
            done = False
            while not done:
                ship = env.next_decision_ship()
                if ship is None:
                    _, _, done, _ = env.step()
                else:
                    action = agent.choose(env.observations()[ship])[0]
                    _, _, done, _ = env.step(ship, action)
            episodes.append(env.metrics())

        all_results[f"initial={initial},rate={rate}"] = aggregate(episodes)
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--agent", required=True, choices=REWARDS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    case = CaseData.from_directory(args.data)
    print(json.dumps(
        run_scenarios(case, args.checkpoint, args.agent, args.seed),
        indent=2,
    ))
