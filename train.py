"""PPO training with an event-driven, centralized decision sequence.

The paper does not disclose its multi-ship PPO buffer.  We model the shared
policy as one centralized decision process: at most one round-robin eligible
ship acts per hour.  A record spans the hourly rewards until the next decision,
so travelling never creates a false terminal or duplicate reward assignment.
"""
import argparse
from pathlib import Path
from config import AGENT0, AGENT1, AGENT2A, AGENT2B, AGENT0_ENVIRONMENT_STEPS, PPOConfig, seed_everything
from data_loader import CaseData
from environment import InlandContainerEnv
from ppo_agent import PPOAgent, RolloutRecord

def _finish_pending(pending, agent, next_state=None, terminated=False, truncated=False):
    if pending is None: return None
    pending['terminated'] = terminated; pending['truncated'] = truncated
    pending['next_value'] = 0. if terminated or next_state is None else agent.value(next_state)
    return RolloutRecord(**pending)

def _accrue_hour(pending, reward, gamma):
    """Add one hourly environment reward to the active SMDP transition."""
    if pending is not None:
        pending['reward'] += pending['discount'] * reward
        pending['discount'] *= gamma
        pending['elapsed_hours'] += 1

def train_stage(case, reward, checkpoint, arrival_rate, updates=None, init=None, seed=0, single_ship=True, environment_steps=None, initial_containers=500, agent_id=None):
    if environment_steps is None and (updates is None or updates < 1): raise ValueError('an explicit unpublished --updates budget is required')
    seed_everything(seed); agent = PPOAgent(270, PPOConfig())
    if init: agent.load(init, load_optimizer=False)
    envs = [InlandContainerEnv(case, arrival_rate, initial_containers, reward, single_ship, seed + env_id) for env_id in range(agent.config.num_envs)]
    for env in envs: env.reset()
    pending = [None] * len(envs); episode_ids = [0] * len(envs); completed_steps = completed_updates = 0
    while environment_steps is None or completed_steps < environment_steps:
        records = []
        # Table 3's 512 steps are hourly steps per environment, not decisions.
        for _ in range(agent.config.rollout_steps):
            for env_id, env in enumerate(envs):
                if environment_steps is not None and completed_steps >= environment_steps: break
                ship_id = env.next_decision_ship()
                if ship_id is not None:
                    state = env.observations()[ship_id]
                    finished = _finish_pending(pending[env_id], agent, state, truncated=False)
                    if finished: records.append(finished)
                    action, log_probability, value = agent.choose(state)
                    pending[env_id] = {'environment_id': env_id, 'trajectory_id': (env_id, episode_ids[env_id]), 'timestep': env.time,
                                       'observation': state, 'action': action, 'log_probability': log_probability, 'value': value,
                                       'reward': 0., 'terminated': False, 'truncated': False, 'next_value': 0., 'discount': 1., 'elapsed_hours': 0}
                    _, reward_value, done, _ = env.step(ship_id, action)
                else:
                    _, reward_value, done, _ = env.step()
                _accrue_hour(pending[env_id], reward_value, agent.config.gamma)
                completed_steps += 1
                if done:
                    finished = _finish_pending(pending[env_id], agent, terminated=True)
                    if finished: records.append(finished)
                    pending[env_id] = None; episode_ids[env_id] += 1; env.reset()
            if environment_steps is not None and completed_steps >= environment_steps: break
        # Do not let an old-policy transition cross an update.  If no policy
        # state exists at the 512-hour boundary, extend collection without
        # selecting actions until an idle ship exists or the episode ends.
        # This is an explicit implementation choice: Table 3's 512 hours is
        # a minimum collection window, with at most a journey-completion drain.
        for env_id, env in enumerate(envs):
            while pending[env_id] is not None:
                next_ship = env.next_decision_ship()
                if next_ship is not None:
                    finished = _finish_pending(pending[env_id], agent, env.observations()[next_ship], truncated=True)
                    if finished: records.append(finished)
                    pending[env_id] = None; break
                _, reward_value, done, _ = env.step()
                _accrue_hour(pending[env_id], reward_value, agent.config.gamma)
                completed_steps += 1
                if done:
                    finished = _finish_pending(pending[env_id], agent, terminated=True)
                    if finished: records.append(finished)
                    pending[env_id] = None; episode_ids[env_id] += 1; env.reset()
        agent.update(records); completed_updates += 1
        if environment_steps is None and completed_updates >= updates: break
    Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
    agent.save(checkpoint, agent_id=agent_id, reward_parameters=reward, seed=seed, parent_checkpoint=init, training_steps=completed_steps)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True); parser.add_argument('--arrival-rate', type=float, required=True, choices=(.5,1.,2.))
    parser.add_argument('--agent0-initial-containers', type=int); parser.add_argument('--updates', type=int, help='Required unpublished update budget for Agents 1, 2a, and 2b.')
    parser.add_argument('--out', default='checkpoints'); parser.add_argument('--agent1-checkpoint'); parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--agents', nargs='+', choices=['0','1','2a','2b','all'], default=['1','2b'])
    args = parser.parse_args(); case = CaseData.from_directory(args.data)
    selected = set(['0','1','2a','2b'] if 'all' in args.agents else args.agents); output = Path(args.out)
    if selected - {'0'} and args.updates is None: parser.error('--updates is required because these training budgets are unpublished')
    if '0' in selected:
        if args.agent0_initial_containers is None: parser.error('--agent0-initial-containers is required; the paper does not publish it')
        train_stage(case, AGENT0, output/'agent0.pt', args.arrival_rate, seed=args.seed, single_ship=False, environment_steps=AGENT0_ENVIRONMENT_STEPS, initial_containers=args.agent0_initial_containers, agent_id='agent0')
    agent1_path = output/'agent1.pt'
    if '1' in selected: train_stage(case, AGENT1, agent1_path, args.arrival_rate, args.updates, seed=args.seed, initial_containers=500, agent_id='agent1')
    if '2a' in selected: train_stage(case, AGENT2A, output/'agent2a.pt', args.arrival_rate, args.updates, seed=args.seed, initial_containers=500, agent_id='agent2a')
    if '2b' in selected:
        parent = Path(args.agent1_checkpoint) if args.agent1_checkpoint else agent1_path
        if not parent.exists(): parser.error('Agent 2b requires --agent1-checkpoint or a just-trained agent1.pt')
        train_stage(case, AGENT2B, output/'agent2b.pt', args.arrival_rate, args.updates, init=parent, seed=args.seed, initial_containers=500, agent_id='agent2b')
