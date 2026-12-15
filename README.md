## 1. Project Objectives

The environment simulates container transportation between 27 inland ports using a fleet of nine heterogeneous ships.

The PPO agent learns which destination port a ship should visit when it becomes available to make a decision. The project focuses on:

- Increasing the number of containers delivered on time.
- Reducing transportation cost.
- Reducing late and undelivered containers.
- Improving fleet capacity utilization.
- Learning a shared destination-selection policy for ships.

## 2. Methodology

### Reinforcement Learning Formulation

The problem is represented as a finite-horizon Markov Decision Process:

\[
(S, A, p, T, r, \rho_0, \gamma)
\]

- **State (`S`):** ship-dependent, egocentric observations describing container demand, urgency, ship capacity and travel information for the 27 ports.
- **Action (`A`):** selection of one of the 27 destination ports.
- **Transition (`p`):** the simulation updates ship movements, arrivals, loading, unloading and shipment availability.
- **Reward (`r`):** combines on-time deliveries and transportation cost, with a terminal term for late/undelivered containers.
- **Horizon (`T`):** 120 hourly simulation steps (five days).
- **Discount (`γ`):** 0.998.

The observation contains ten features per port, giving 270 values for 27 ports. The policy is shared across ships and receives the acting ship's observation.

### PPO Agent

The project uses an actor-critic PPO agent with:

- Shared hidden layers: 128, 64 and 32 units.
- `Tanh` activation.
- Separate policy and value output heads.
- Categorical destination-action distribution.
- Generalized Advantage Estimation (GAE).

Published PPO settings represented in the configuration include:

| Parameter | Value |
|---|---:|
| Discount factor (`γ`) | 0.998 |
| GAE lambda | 0.95 |
| Learning rate | 0.0003 |
| Minibatch size | 64 |
| Parallel environments | 28 |
| Rollout steps per environment/update | 512 |

Some PPO implementation settings are not specified in the paper and remain implementation choices. Refer to `config.py` for the actual values used.

### Reward Function

The per-step reward is implemented as:

\[
r_t = \delta \, CD_t - \beta \, TC_t
\]

where:

- \(CD_t\): containers delivered on time at timestep \(t\).
- \(TC_t\): transportation cost incurred at timestep \(t\).
- \(\delta,\beta\): agent-specific reward parameters.

The paper prints the terminal term with a positive sign, \(+\nu UC\), but describes \(\nu\) as a penalty. This implementation follows the explanatory text and uses a negative terminal penalty. This is a documented interpretation of a sign inconsistency in the publication, not literal agreement with the printed equation.

The reward parameters for Agents 0, 1, 2a and 2b are defined in `config.py`.

## 3. Project Structure

```text
OFFSHORE/
├── config.py                 # Environment, PPO and agent configurations
├── data_loader.py            # Loads case data and route-level demand statistics
├── environment.py            # Inland shipping simulation and transitions
├── state.py                  # Ship-specific 270-dimensional state construction
├── reward.py                 # Transition and terminal reward calculations
├── ppo_agent.py              # PPO actor-critic, GAE, update and checkpoint logic
├── train.py                  # Training entry point for Agents 0, 1, 2a and 2b
├── evaluate.py               # Evaluation over the nine demand scenarios
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── AUDIT_REPORT.md            # Research-to-code audit and known limitations
└── DATASET/
    ├── route_statistics.csv  # Route-level demand statistics
    ├── travel_times.csv      # Directed port-to-port travel times
    ├── ships.csv             # Fleet capacities and initial positions
    └── requests.csv          # Included request data; not used by the stochastic generator
```

The loader requires `route_statistics.csv`, `travel_times.csv` and `ships.csv`. The simulator generates demand from route-level statistics. `requests.csv` is included in the dataset but is not replayed as the main demand source.

## 4. Dataset Description

| File | Purpose |
|---|---|
| `route_statistics.csv` | Route request counts and quantity/weight distribution statistics |
| `travel_times.csv` | Directed travel duration between ports |
| `ships.csv` | Ship identifiers, capacities and initial locations |
| `requests.csv` | Supplied request records; not consumed by the current stochastic demand-generation path |

The current supplied dataset contains 115 route-statistics records, 702 directed non-self travel-time records and nine ships. It is a reconstructed/synthetic dataset. It should not be described as the original confidential industrial dataset from the paper.

The demand-generation implementation uses route statistics to sample shipment requests and container attributes. Confirm the exact CSV column names against `data_loader.py` if replacing the dataset.

## 5. Installation

### Requirements

- Python 3.10 or later is recommended.
- PyTorch and the packages listed in `requirements.txt`.
- Windows, Linux or macOS.
- CPU execution is supported; a compatible GPU may accelerate training.

### Setup

From the project root:

```bash
python -m venv .venv
```

Activate the environment.

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Check the Python installation:

```bash
python --version
python -c "import torch; print('PyTorch:', torch.__version__)"
```

## 6. Verify the Project

Compile all Python modules:

```bash
python -m compileall -q .
```

Check that the dataset loads:

```bash
python -c "from data_loader import CaseData; d=CaseData.from_directory('DATASET'); print('Routes:', len(d.routes)); print('Travel matrix:', d.travel.shape); print('Ships:', len(d.ships))"
```

A successful data-load check does not prove that training or research reproduction is correct. Run the environment and training tests before launching long experiments.

## 7. Training

All commands below should be run from the project root.

### Train Agent 1

```bash
python train.py --data DATASET --arrival-rate 1 --updates 1 --out checkpoints --agents 1 --seed 42
```

`--updates 1` is a short smoke-test budget, not a published training budget. The paper's exact update budget for this agent is not specified.

### Train Agent 2a

```bash
python train.py --data DATASET --arrival-rate 1 --updates 1 --out checkpoints --agents 2a --seed 42
```

### Train Agent 2b

Agent 2b fine-tunes from an Agent 1 checkpoint:

```bash
python train.py --data DATASET --arrival-rate 1 --updates 1 --out checkpoints --agents 2b --agent1-checkpoint checkpoints/agent1.pt --seed 42
```

### Train Agent 0

The paper specifies an 8-million-environment-step budget for Agent 0. The initial container count is not published and must be supplied explicitly:

```bash
python train.py --data DATASET --arrival-rate 1 --agent0-initial-containers 500 --out checkpoints --agents 0 --seed 42
```

`500` is an example input, not a value established by the paper. Document the chosen value in experiment records.

### Train Multiple Agents

The CLI supports selecting agents with `--agents`. For example:

```bash
python train.py --data DATASET --arrival-rate 1 --updates 1 --out checkpoints --agents 1 2a --seed 42
```

Training budgets not specified by the paper must be selected explicitly and reported as implementation choices.

## 8. Evaluation

Evaluate a trained checkpoint using:

```bash
python evaluate.py --data DATASET --checkpoint checkpoints/agent1.pt --agent 1 --seed 42
```

Other agent identifiers:

```bash
python evaluate.py --data DATASET --checkpoint checkpoints/agent2a.pt --agent 2a --seed 42
python evaluate.py --data DATASET --checkpoint checkpoints/agent2b.pt --agent 2b --seed 42
python evaluate.py --data DATASET --checkpoint checkpoints/agent0.pt --agent 0 --seed 42
```

The evaluation configuration uses the nine combinations of:

- Initial confirmed demand: 1,000, 3,000 and 5,000 containers.
- Request arrival rate: 0.5, 1 and 2 requests per hour.
- 20 episodes per scenario.

This results in 180 episodes per evaluated agent. Full evaluation can take considerable time.

## 9. Reported Metrics

The evaluation code reports episode-level measures including:

- Generated containers.
- Delivered containers.
- Late-delivered containers.
- Undelivered late containers.
- Delivered percentage.
- Late percentage.
- Average lateness.
- Transportation cost.
- Average capacity utilization.
- Relocations.

Use the definitions and units in `environment.py` and `evaluate.py` when interpreting results. Do not compare values across experiments unless the demand scenario, random seeds, fleet, reward parameters and evaluation procedure are consistent.

## 10. RL-Only Scope

The destination-selection solution uses PPO reinforcement learning. Alternative destination-selection policies and optimization approaches, such as random, capacity, urgency, closeness and hybrid heuristic policies, are intentionally excluded from this RL-only project version.

The loading and unloading procedures remain part of the environment's operational mechanics; they are not alternative destination-selection solvers.

Because heuristic baselines are excluded, this version does not reproduce the paper's complete benchmark comparison tables.

