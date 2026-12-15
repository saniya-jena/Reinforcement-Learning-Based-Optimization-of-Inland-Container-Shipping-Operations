"""Hourly inland-container MDP with sequential centralized ship decisions.

At each hour, already-arrived ships unload, demand becomes visible, one eligible
ship may be dispatched, then every ship progresses for one hour.  The source
does not disclose how multiple idle ships are ordered; this implementation uses
a reproducible round-robin order by ship index.
"""
from dataclasses import dataclass, field
import numpy as np
from config import HORIZON, PORTS
from data_loader import DemandGenerator, ShipSpec, Container
from reward import transition_reward, terminal_reward
from state import state_for

@dataclass
class Ship:
    ship_id: str; capacity: float; port: int; cargo: list[Container] = field(default_factory=list)
    destination: int | None = None; remaining: float = 0.; route_duration: float = 0.; travelled_on_route: float = 0.
    @property
    def used_teu(self): return sum(c.teu for c in self.cargo)
    @property
    def free_capacity(self): return self.capacity - self.used_teu
    @property
    def idle(self): return self.remaining <= 1e-12

class InlandContainerEnv:
    """A 27-action environment. ``step`` dispatches at most one idle ship."""
    def __init__(self, case, demand_rate, initial_containers, reward_parameters, single_ship=False, seed=None):
        specs = case.ships[:1] if single_ship else case.ships
        if single_ship: specs = [ShipSpec(specs[0].ship_id, 256., specs[0].initial_port)]
        self.specs, self.travel, self.routes = specs, case.travel, case.routes
        self.rate, self.initial_n, self.reward_params, self.seed = demand_rate, initial_containers, reward_parameters, seed

    def reset(self, seed=None):
        if seed is not None: self.seed = seed
        self.generator, self.rng, self.time, self.next_ship_cursor = DemandGenerator(self.routes, self.seed), np.random.default_rng(self.seed), 0, 0
        self.requests = self.generator.initial_until(self.initial_n)
        self.waiting = [container for request in self.requests for container in request.containers]
        self.delivered = []; self.relocations = 0; self.utilization = []
        self.reward_arrival_cost = 0.; self.evaluation_travel_time = 0.; self.completed_travel_time = 0.; self.unfinished_travel_time = 0.
        self.ships = [Ship(spec.ship_id, spec.capacity, spec.initial_port if spec.initial_port is not None else int(self.rng.integers(PORTS))) for spec in self.specs]
        return self.observations()

    def eligible_ship_ids(self):
        """Deterministic centralized order, rotating to avoid fixed-index priority."""
        ids = [i for i, ship in enumerate(self.ships) if ship.idle]
        if not ids: return []
        return sorted(ids, key=lambda i: ((i - self.next_ship_cursor) % len(self.ships), i))

    def next_decision_ship(self):
        ids = self.eligible_ship_ids()
        return ids[0] if ids else None

    def observations(self):
        return {i: state_for(self, self.ships[i]) for i in self.eligible_ship_ids()}

    def _load(self, ship, target):
        available = [c for c in self.waiting if c.origin == ship.port and c.arrival <= self.time and c.status == 'waiting']
        # Destination cargo is deadline ordered; all other cargo is reproducibly
        # randomized, as the paper specifies only random leave-behind selection.
        priority = sorted((c for c in available if c.destination == target), key=lambda c: (c.due, c.container_id))
        remainder = [c for c in available if c.destination != target]; self.rng.shuffle(remainder)
        for container in priority + remainder:
            if container.teu <= ship.free_capacity:
                container.status = 'onboard'; ship.cargo.append(container); self.waiting.remove(container)

    def _unload(self, ship):
        arriving = [c for c in ship.cargo if c.destination == ship.port]
        ship.cargo[:] = [c for c in ship.cargo if c.destination != ship.port]
        for container in arriving:
            if container.status != 'onboard': raise RuntimeError('container delivered more than once')
            container.status = 'delivered'; container.delivery_time = self.time; self.delivered.append(container)
        return sum(container.delivery_time <= container.due for container in arriving)

    def _dispatch(self, ship_id, action):
        if ship_id != self.next_decision_ship(): raise ValueError('ship is not the next centralized eligible decision')
        if not 0 <= action < PORTS: raise ValueError('action must be one of 27 destination ports')
        ship = self.ships[ship_id]
        duration = float(self.travel[ship.port, action])
        # Staying is explicitly one additional time unit despite a zero diagonal.
        if action == ship.port: duration = 1.
        self._load(ship, action)
        self.relocations += int(action != ship.port); ship.destination = action
        ship.route_duration, ship.remaining, ship.travelled_on_route = duration, duration, 0.
        self.next_ship_cursor = (ship_id + 1) % len(self.ships)

    def _advance_hour(self):
        delivered, arrival_cost = 0, 0.
        # Paper capacity utilization is the fraction of ship capacity occupied,
        # averaged over episode time and across ships, not averaged per dispatch.
        self.utilization.extend(ship.used_teu / ship.capacity for ship in self.ships)
        travelling = [ship for ship in self.ships if not ship.idle]
        for ship in travelling:
            elapsed = min(1., ship.remaining)
            ship.remaining -= elapsed; ship.travelled_on_route += elapsed
            self.evaluation_travel_time += elapsed
        self.time += 1
        for ship in travelling:
            if ship.idle:
                ship.remaining = 0.; ship.port = ship.destination
                delivered += self._unload(ship)
                # Paper reward charges travel duration only when arrival occurs.
                arrival_cost += ship.route_duration; self.completed_travel_time += ship.route_duration
        self.reward_arrival_cost += arrival_cost
        # The hourly model settles a fractional completion at the next clock
        # boundary.  Its route cost remains the underlying fractional d_ij.
        # No stochastic demand is created at t=T: there is no later interval
        # in which that request can enter the decision process.
        if self.time < HORIZON: self._add_arrivals()
        self.unfinished_travel_time = sum(ship.travelled_on_route for ship in self.ships if not ship.idle)
        done = self.time >= HORIZON
        reward = transition_reward(delivered, arrival_cost, self.reward_params)
        if done: reward += terminal_reward(self.terminal_categories()['undelivered_late'], self.reward_params)
        return reward, done, {'delivered_on_time': delivered, 'arrival_transportation_cost': arrival_cost}

    def _add_arrivals(self):
        requests = self.generator.arrivals(self.rate, self.time)
        self.requests.extend(requests); self.waiting.extend(container for request in requests for container in request.containers)

    def step(self, ship_id=None, action=None):
        """Dispatch the next eligible ship, then advance one hour.

        A no-dispatch transition is permitted only when every ship is travelling.
        The published action space contains destination-port choices, not a
        separate voluntary-wait/no-op action for an idle ship.
        """
        if (ship_id is None) != (action is None):
            raise ValueError('ship_id and action must be supplied together')
        if ship_id is None:
            if self.next_decision_ship() is not None:
                raise ValueError('an idle ship is available; a destination action is required')
        else:
            if not isinstance(action, (int, np.integer)):
                raise ValueError('action must be an integer destination-port index')
            self._dispatch(ship_id, int(action))
        reward, done, info = self._advance_hour()
        info.update(self.metrics() if done else {})
        return self.observations(), reward, done, info

    def terminal_categories(self):
        onboard = [container for ship in self.ships for container in ship.cargo]; undelivered = self.waiting + onboard
        return {'generated_containers': sum(request.count for request in self.requests), 'generated_teu': sum(request.teu for request in self.requests),
                'delivered_containers': len(self.delivered), 'delivered_teu': sum(c.teu for c in self.delivered),
                'on_time_delivered': sum(c.delivery_time <= c.due for c in self.delivered), 'late_delivered': sum(c.delivery_time > c.due for c in self.delivered),
                'undelivered_late': sum(c.due < self.time for c in undelivered), 'undelivered_teu': sum(c.teu for c in undelivered),
                'waiting_late': sum(c.due < self.time for c in self.waiting), 'onboard_late': sum(c.due < self.time for c in onboard),
                'average_lateness': float(np.mean([c.lateness for c in self.delivered if c.delivery_time > c.due]) * 60.0) if any(c.delivery_time > c.due for c in self.delivered) else 0., 'maximum_lateness': max((c.lateness for c in self.delivered), default=0) * 60.0}

    def metrics(self):
        data = self.terminal_categories()
        data.update({'transportation_cost': self.evaluation_travel_time, 'reward_arrival_cost': self.reward_arrival_cost,
                     'completed_travel_time': self.completed_travel_time, 'unfinished_travel_time': self.unfinished_travel_time,
                     'average_capacity_utilization': float(np.mean(self.utilization)) if self.utilization else 0., 'relocations': self.relocations})
        return data

    def state_diagnostics(self):
        """Observed feature ranges; s is intentionally not clipped."""
        states = list(self.observations().values())
        if not states: return {'ship_arrival_min': 0., 'ship_arrival_max': 0.}
        values = np.asarray(states).reshape(len(states), 10, PORTS)[:, 8, :]
        return {'ship_arrival_min': float(values.min()), 'ship_arrival_max': float(values.max())}
