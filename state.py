"""Per-ship egocentric state representation from paper Section 3.2.2.

Feature order per port: c, f, w, ws, ud, k, u, us, s, travel.
The existing implementation flattens the (feature, port) matrix in NumPy
C-order (feature-major). The paper does not prescribe a flattening order.
"""
import numpy as np
from config import PORTS, URGENCY_THRESHOLD, SHIP_ARRIVAL_SCALE, PAPER_MAX_TRAVEL_HOURS

FEATURES = ('c', 'f', 'w', 'ws', 'ud', 'k', 'u', 'us', 's', 'travel')


def _urgency(due, now):
    """Paper Eq./definition: max(0, 1 - remaining_due_time / d_threshold)."""
    if due is None:
        return 0.0
    # The paper explicitly bounds urgency to [0, 1], with 1 once overdue.
    return min(1.0, max(0.0, 1.0 - (due - now) / URGENCY_THRESHOLD))


def state_for(env, ship):
    """Build the ten published per-port features for an idle current ship.

    `ws`/`us` represent cargo becoming available at the next one-hour
    timestep. `s` uses the paper's discounted future-capacity expression:
    sum_s (free_capacity_s / rho) / (1 + remaining_travel_time_s**2).
    """
    cap, here = ship.capacity, ship.port
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("current ship capacity must be finite and positive")
    if not isinstance(here, (int, np.integer)) or not 0 <= here < PORTS:
        raise ValueError("state_for requires the current ship to be idle at a valid port")
    if URGENCY_THRESHOLD <= 0 or SHIP_ARRIVAL_SCALE <= 0 or PAPER_MAX_TRAVEL_HOURS <= 0:
        raise ValueError("published state normalization constants must be positive")
    travel = np.asarray(env.travel)
    if travel.shape != (PORTS, PORTS):
        raise ValueError(f"travel matrix must have shape ({PORTS}, {PORTS})")
    if not np.isfinite(travel).all():
        raise ValueError("travel matrix contains non-finite values")

    x = np.zeros((10, PORTS), dtype=np.float32)

    def available(origin, destination=None):
        return [
            c for c in env.waiting
            if c.origin == origin
            and c.arrival <= env.time
            and (destination is None or c.destination == destination)
        ]

    def next_hour(origin):
        return [
            c for c in env.waiting
            if c.origin == origin and c.arrival == env.time + 1
        ]

    for port in range(PORTS):
        onboard = [c for c in ship.cargo if c.destination == port]
        local = available(here, port)
        remote = [] if port == here else available(port)
        incoming = [] if port == here else next_hour(port)

        # c_p, f_p, w_p, ws_p: capacity percentages on the current ship.
        x[0, port] = sum(c.teu for c in onboard) / cap
        x[1, port] = min(1.0, sum(c.teu for c in local) / cap)
        x[2, port] = sum(c.teu for c in remote) / cap
        x[3, port] = sum(c.teu for c in incoming) / cap

        # ud_p, k_p, u_p, us_p: urgency of the earliest-due relevant container.
        x[4, port] = _urgency(min((c.due for c in onboard), default=None), env.time)
        x[5, port] = _urgency(min((c.due for c in local), default=None), env.time)
        x[6, port] = _urgency(min((c.due for c in remote), default=None), env.time)
        x[7, port] = _urgency(min((c.due for c in incoming), default=None), env.time)

        # s_p: future free ship capacity discounted by remaining sailing time.
        x[8, port] = sum(
            (other.free_capacity / SHIP_ARRIVAL_SCALE) / (1.0 + other.remaining ** 2)
            for other in env.ships
            if other.destination == port and other.remaining > 0
        )

        # t_op,p: travel time normalized by the paper's 3.92-hour maximum.
        x[9, port] = travel[here, port] / PAPER_MAX_TRAVEL_HOURS

    if not np.isfinite(x).all():
        raise ValueError("computed state contains non-finite feature values")
    return x.reshape(-1)
