"""Case-data loading and published stochastic request generation.

``DATASET`` is synthetic replacement data, not the unavailable industrial data.
"""
from dataclasses import dataclass, field
from pathlib import Path
import csv
import numpy as np
from config import PORTS, PAPER_MAX_TRAVEL_HOURS, INITIAL_ARRIVAL_MAX, DUE_MIN, DUE_MAX

@dataclass(frozen=True)
class RouteStat:
    origin: int; destination: int; n_requests: float; mean_quantity: float; std_quantity: float; mean_weight: float; std_weight: float

@dataclass(frozen=True)
class ShipSpec:
    ship_id: str; capacity: float; initial_port: int | None = None

@dataclass
class Container:
    container_id: str; request_id: str; origin: int; destination: int; arrival: int; due: int; teu: int; weight: float
    status: str = 'waiting'
    delivery_time: int | None = None
    @property
    def lateness(self) -> int:
        return 0 if self.delivery_time is None else max(0, self.delivery_time - self.due)

@dataclass
class Bulk:
    """Request-level identity with independently transportable containers."""
    request_id: str; origin: int; destination: int; arrival: int; due: int; containers: list[Container] = field(default_factory=list)
    @property
    def count(self): return len(self.containers)
    @property
    def teu(self): return sum(c.teu for c in self.containers)
    @property
    def total_weight(self): return sum(c.weight for c in self.containers)

class CaseData:
    def __init__(self, routes, travel, ships):
        if len(ships) != 9: raise ValueError('The published full environment requires exactly 9 ships.')
        if not routes or len({(r.origin, r.destination) for r in routes}) != len(routes): raise ValueError('route statistics must be nonempty and unique')
        if any(not (0 <= r.origin < PORTS and 0 <= r.destination < PORTS and r.origin != r.destination) for r in routes): raise ValueError('invalid route port IDs')
        mask = ~np.eye(PORTS, dtype=bool)
        if travel.shape != (PORTS, PORTS) or not np.isfinite(travel[mask]).all() or np.any(travel[mask] <= 0): raise ValueError('travel matrix must cover every distinct pair')
        if float(travel[mask].max()) > PAPER_MAX_TRAVEL_HOURS + 1e-9: raise ValueError('travel time exceeds published 3.92-hour state scale')
        if any(not np.isfinite(v) or v < 0 for r in routes for v in (r.n_requests,r.mean_quantity,r.std_quantity,r.mean_weight,r.std_weight)) or any(r.n_requests == 0 or r.mean_quantity == 0 or r.mean_weight == 0 for r in routes): raise ValueError('invalid route statistic')
        if len({s.ship_id for s in ships}) != len(ships) or any(not s.ship_id or not np.isfinite(s.capacity) or s.capacity <= 0 or (s.initial_port is not None and not 0 <= s.initial_port < PORTS) for s in ships): raise ValueError('invalid ship specification')
        self.routes, self.travel, self.ships = routes, travel, ships

    @classmethod
    def from_directory(cls, directory):
        root = Path(directory); required = [root/'route_statistics.csv', root/'travel_times.csv', root/'ships.csv']
        missing = [str(p) for p in required if not p.exists()]
        if missing: raise FileNotFoundError('Missing dataset inputs: ' + ', '.join(missing))
        def rows(path, columns):
            """Read CSV rows using canonical names and documented dataset aliases."""
            aliases = {
                'origin': ('origin', 'origin_port'),
                'destination': ('destination', 'destination_port'),
                'mean_weight': ('mean_weight', 'mean_container_weight_kg'),
                'std_weight': ('std_weight', 'std_container_weight_kg'),
                'hours': ('hours', 'travel_time_hours'),
                'capacity': ('capacity', 'capacity_teu'),
                'initial_port': ('initial_port', 'initial_port_id'),
            }
            with open(path, newline='', encoding='utf-8-sig') as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                if len(headers) != len(set(headers)):
                    raise ValueError(f'{path.name} contains duplicate column names')
                selected = {}
                for column in columns:
                    candidates = aliases.get(column, (column,))
                    matches = [name for name in candidates if name in headers]
                    if len(matches) != 1:
                        raise ValueError(
                            f'{path.name} requires column {column!r}; '
                            f'accepted headers: {candidates}; found: {headers}'
                        )
                    selected[column] = matches[0]
                result = []
                for line_number, row in enumerate(reader, start=2):
                    if None in row or any(row.get(selected[c]) is None or
                                          not str(row[selected[c]]).strip()
                                          for c in columns):
                        raise ValueError(f'{path.name} has missing/extra data at line {line_number}')
                    result.append({c: row[selected[c]].strip() for c in columns})
                if not result:
                    raise ValueError(f'{path.name} contains no data rows')
                return result

        route_columns = ['origin', 'destination', 'n_requests', 'mean_quantity',
                         'std_quantity', 'mean_weight', 'std_weight']
        try:
            routes = [
                RouteStat(int(r['origin']), int(r['destination']),
                          float(r['n_requests']), float(r['mean_quantity']),
                          float(r['std_quantity']), float(r['mean_weight']),
                          float(r['std_weight']))
                for r in rows(required[0], route_columns)
            ]
            travel = np.zeros((PORTS, PORTS)); seen = set()
            for r in rows(required[1], ['origin', 'destination', 'hours']):
                o, d, h = int(r['origin']), int(r['destination']), float(r['hours'])
                if (not (0 <= o < PORTS and 0 <= d < PORTS and o != d
                         and np.isfinite(h) and h > 0) or (o, d) in seen):
                    raise ValueError('invalid or duplicate travel-time row')
                seen.add((o, d)); travel[o, d] = h
            if len(seen) != PORTS * (PORTS - 1):
                raise ValueError('travel_times.csv must contain 702 directed non-self pairs')
            ships = [
                ShipSpec(r['ship_id'], float(r['capacity']),
                         int(r['initial_port']) if r['initial_port'] else None)
                for r in rows(required[2], ['ship_id', 'capacity', 'initial_port'])
            ]
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid case dataset: {exc}') from exc
        return cls(routes, travel, ships)

class DemandGenerator:
    def __init__(self, routes, seed=None):
        self.routes, self.rng = routes, np.random.default_rng(seed)
        weights = np.array([r.n_requests for r in routes], dtype=float); self.probabilities = weights / weights.sum()
        self.request_index = self.container_index = 0
    def request(self, arrival: int) -> Bulk:
        r = self.routes[self.rng.choice(len(self.routes), p=self.probabilities)]
        count = max(1, int(round(self.rng.normal(r.mean_quantity, r.std_quantity))))
        due = arrival + int(self.rng.integers(DUE_MIN, DUE_MAX + 1))
        request_id = f'request-{self.request_index}'; self.request_index += 1
        sizes = self.rng.choice((1, 2), size=count)  # published equal probability
        weights = np.maximum(0., self.rng.normal(r.mean_weight, r.std_weight, size=count))
        containers = []
        for teu, weight in zip(sizes, weights):
            container_id = f'container-{self.container_index}'; self.container_index += 1
            containers.append(Container(container_id, request_id, r.origin, r.destination, arrival, due, int(teu), float(weight)))
        return Bulk(request_id, r.origin, r.destination, arrival, due, containers)
    def initial_until(self, target_containers: int):
        requests, count = [], 0
        while count < target_containers:
            request = self.request(int(self.rng.integers(0, INITIAL_ARRIVAL_MAX + 1)))
            # NC is specified as a container count.  Keep the final request's
            # identity and attributes but retain only the remaining containers.
            remaining = target_containers - count
            if request.count > remaining:
                request.containers = request.containers[:remaining]
            requests.append(request); count += request.count
        return requests
    def arrivals(self, rate: float, arrival: int):
        return [self.request(arrival) for _ in range(self.rng.poisson(rate))]
