"""Shared routines for the trajectory-based safety examples.

Each notebook generates its own data and selects the calculations to run.
Records have shape (number of trajectories, horizon + 1, state dimension).
fit returns (offset, upper weights, lower weights, margin, input interval).
The input interval is None for robust verification.
"""

from dataclasses import dataclass, replace
from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction as F
from functools import lru_cache
from statistics import median
from time import perf_counter

import cvxpy as cp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle


# 1. Trajectory features and barrier synthesis
# Columns are P_1,...,P_N,Q_1,...,Q_N. The final state is a successor
# witness for control, and a candidate match in the robust problem.

ALPHA = F(11, 10)
TIME_MAPS = ("reciprocal", "exponential", "inverse_quadratic", "shifted_reciprocal")


@lru_cache(maxsize=None)
def time_bounds(t, transform):
    """Enclose the value at a last matching time. None denotes an empty set."""
    if t is None:
        v = ALPHA
    elif transform == "reciprocal":
        v = F(1, t + 1)
    elif transform == "inverse_quadratic":
        v = F(1, t * t + 1)
    elif transform == "shifted_reciprocal":
        v = F(t + 2, 2 * (t + 1))
    elif transform == "exponential":
        if t == 0:
            return F(1), F(1)
        ctx = Context(prec=80)
        y = ctx.exp(Decimal(-t))
        return F(ctx.next_minus(y)), F(ctx.next_plus(y))
    else:
        raise ValueError("Unknown time map")
    return v, v


def fractions(values):
    a = np.asarray(values)
    return np.array([F(x) for x in a.flat], dtype=object).reshape(a.shape)


def outward(value, upper):
    """Round a rational or decimal enclosure toward its exterior."""
    exact = F(value)
    result = float(exact)
    if (upper and F(result) < exact) or (not upper and F(result) > exact):
        result = np.nextafter(result, np.inf if upper else -np.inf)
    return result


@dataclass
class Records:
    lo: np.ndarray
    hi: np.ndarray
    safe: tuple
    initial: np.ndarray
    unsafe: np.ndarray
    policies: tuple = ()
    radius_limit: F = F(0)
    contraction: F = F(0)
    eta: F = F(0)
    disturbances: np.ndarray | None = None
    exact: tuple = ()

    @property
    def horizon(self):
        return self.lo.shape[1] - 1


def feature_rows(data, transform):
    """Upper bounds on initial boxes and lower bounds on unsafe boxes."""
    lo, hi = fractions(data.lo), fractions(data.hi)
    T = data.horizon
    if data.policies:
        lo, hi = lo[:, :T], hi[:, :T]
        radius = 0
    else:
        radius = np.array(
            [data.radius_limit * (1 - data.contraction**t) for t in range(T + 1)], dtype=object
        )[None, :, None]

    def last(points, reference, upper_feature, endpoint):
        values = []
        for x in points:
            matches = np.all(x <= reference if upper_feature else x >= reference, axis=2)
            row = []
            for match in matches:
                times = np.flatnonzero(match)
                t = int(times[-1]) if len(times) else None
                row.append(time_bounds(t, transform)[endpoint])
            values.append(row)
        return np.array(values, dtype=object)

    # The opposite initial query shifts cancel eta in both features.
    start, avoid = fractions(data.initial), fractions(data.unsafe)
    U = np.hstack((last(start[:, 1], lo + radius, True, 1), last(start[:, 0], hi - radius, False, 1)))
    L = np.hstack(
        (
            last(avoid[:, 0], hi + radius + data.eta, True, 0),
            last(avoid[:, 1], lo - radius - data.eta, False, 0),
        )
    )
    if not data.policies:
        limit = F(1, 2) if transform == "shifted_reciprocal" else F(0)
        L = np.maximum(L - (time_bounds(T, transform)[1] - limit), limit)
    return U, L


def input_interval(policies, p=(), q=()):
    """Exact common input box for zero-based upper and lower feature indices."""
    lower, upper = np.array(INPUT_LOW), np.array(INPUT_HIGH)
    for k in p:
        upper = np.minimum(upper, policies[k])
    for k in q:
        lower = np.maximum(lower, policies[k])
    if np.any(lower > upper):
        return None
    return lower, upper


def input_constraints(data):
    """Admissible support in the single control cell of the traffic example."""
    n = len(data.lo)
    if not data.policies:
        return np.ones(2 * n, bool), [], None
    # The exact policies can coincide with the physical limits, e.g. at 1/10.
    # Use the same rational intersection for singletons, pairs and the final support.
    policies = data.policies
    falling = np.all(data.hi[:, -1] <= data.lo[:, -2], axis=1)
    rising = np.all(data.lo[:, -1] >= data.hi[:, -2], axis=1)
    for k in range(n):
        falling[k] &= input_interval(policies, p=[k]) is not None
        rising[k] &= input_interval(policies, q=[k]) is not None
    edges = [
        (i, n + j)
        for i in np.flatnonzero(falling)
        for j in np.flatnonzero(rising)
        if input_interval(policies, [i], [j]) is None
    ]
    return np.r_[falling, rising], edges, policies


def fit(data, transform="reciprocal", *, timings=None):
    """Normalized LP or support MILP with rational evaluation of the resulting margin."""
    start = perf_counter()
    U, L = feature_rows(data, transform)
    allowed, edges, policies = input_constraints(data)
    prepared = perf_counter()
    m = len(allowed)
    w = cp.Variable(m, nonneg=True)
    a, rho = cp.Variable(), cp.Variable()
    constraints = [cp.sum(w) == 1, a + U.astype(float) @ w <= -rho, a + L.astype(float) @ w >= rho]
    if np.any(~allowed):
        constraints.append(w[~allowed] == 0)
    if edges:
        z = cp.Variable(m, boolean=True)
        constraints.append(w <= z)
        constraints.extend(z[i] + z[j] <= 1 for i, j in edges)
    problem = cp.Problem(cp.Maximize(rho), constraints)
    problem.solve(solver="SCIPY")
    if problem.status != "optimal":
        raise RuntimeError(f"Inconclusive fit ({problem.status})")
    weights = np.maximum(w.value, 0)
    weights[~allowed] = 0
    if edges:
        weights[z.value < 0.5] = 0
    if weights.sum() <= 0:
        raise ArithmeticError("Empty support")
    weights /= weights.sum()
    solved = perf_counter()
    # Center the offset, then evaluate signs using rational enclosures.
    a = -float(np.max(U.astype(float) @ weights) + np.min(L.astype(float) @ weights)) / 2
    margin = min(-max(F(a) + U @ fractions(weights)), min(F(a) + L @ fractions(weights)))
    if margin <= 0:
        raise ArithmeticError("The computed weights give no positive certified margin")
    b, c = np.split(weights, 2)
    interval = None
    if policies is not None:
        interval = input_interval(policies, np.flatnonzero(b), np.flatnonzero(c))
        if interval is None:
            raise ArithmeticError("No common physical input")
    if timings is not None:
        timings.update(features_ms=1000 * (prepared - start), solve_ms=1000 * (solved - prepared),
                       check_ms=1000 * (perf_counter() - solved))
    return a, b, c, float(margin), interval


def check_witness(data, offset, weights, rho):
    """Check the rational coefficients printed in the paper on every specification box."""
    U, L = feature_rows(data, "reciprocal")
    w = fractions(weights)
    allowed, _, policies = input_constraints(data)
    if min(w) < 0 or sum(w) != 1 or np.any(w[~allowed]):
        raise ArithmeticError("Invalid support or normalization")
    if policies:
        p, q = np.split(w, 2)
        if input_interval(policies, np.flatnonzero(p), np.flatnonzero(q)) is None:
            raise ArithmeticError("Incompatible active features")
    if rho <= 0 or max(offset + U @ w) != -rho or min(offset + L @ w) != rho:
        raise ArithmeticError("The exact margin differs from the proposed value")
    print(f"Exact margin {rho} on {len(U) + len(L)} specification boxes")


# 2. Example 1 — disturbed ten-species population model


N = 10
TAU, COUPLING, SELF = F(1, 4), F(1, 512), F(1, 16)
GROWTH = tuple(F(72 + i, 256) for i in range(N))
DISTURBANCE, DW, LX, LW = F(1, 8192), F(1, 4096), F(255, 256), F(1)
RADIUS_LIMIT = LW * DW / (1 - LX)
PRECISION = 80
DOMAIN = np.array([[3.0] * N, [8.0] * N])


def population_step(x, w):
    x, w = list(map(F, x)), list(map(F, w))
    if len(x) != N or len(w) != N:
        raise ValueError("Expected ten states and ten disturbances")
    return [
        x[i]
        + TAU * x[i] * (GROWTH[i] + COUPLING * (x[(i - 1) % N] + x[(i + 1) % N]) - SELF * x[i])
        + w[i]
        for i in range(N)
    ]


def invariant_box(lower, upper):
    """Bound the successor and the row sums of the population Jacobian on a box."""
    lo, hi = list(map(F, lower)), list(map(F, upper))
    if len(lo) != N or len(hi) != N or any(not 0 <= a <= b for a, b in zip(lo, hi)):
        raise ValueError("Expected a nonnegative ten-dimensional box")
    diagonal_min = [
        1 + TAU * (GROWTH[i] + COUPLING * (lo[(i - 1) % N] + lo[(i + 1) % N]) - 2 * SELF * hi[i])
        for i in range(N)
    ]
    # The row sum is affine; its own-state coefficient is negative.
    row_max = [
        1
        + TAU
        * (
            GROWTH[i]
            + COUPLING * (hi[(i - 1) % N] + hi[(i + 1) % N])
            + (2 * COUPLING - 2 * SELF) * lo[i]
        )
        for i in range(N)
    ]
    fl, fh = population_step(lo, [-DISTURBANCE] * N), population_step(hi, [DISTURBANCE] * N)
    low_slack = [a - b for a, b in zip(fl, lo)]
    high_slack = [a - b for a, b in zip(hi, fh)]
    monotone = min(diagonal_min) >= 0
    return monotone and min(low_slack + high_slack) >= 0, max(row_max)


def disturbance(k, t):
    return [DISTURBANCE * (-1, 0, 1, 0)[(t + i + 2 * k) % 4] for i in range(N)]


class Intervals:
    def __init__(self):
        self.down = Context(prec=PRECISION, rounding=ROUND_FLOOR)
        self.up = Context(prec=PRECISION, rounding=ROUND_CEILING)

    @staticmethod
    def point(v):
        if isinstance(v, F):
            # Only terminating, small dyadic model constants enter here.
            v = Context(prec=PRECISION).divide(Decimal(v.numerator), Decimal(v.denominator))
        elif not isinstance(v, Decimal):
            v = Decimal(v)
        return v, v

    def add(self, a, b):
        return self.down.add(a[0], b[0]), self.up.add(a[1], b[1])

    def sub(self, a, b):
        return self.down.subtract(a[0], b[1]), self.up.subtract(a[1], b[0])

    def mul(self, a, b):
        return (
            min(self.down.multiply(x, y) for x in a for y in b),
            max(self.up.multiply(x, y) for x in a for y in b),
        )

    def vertex_step(self, x, w):
        x = [self.point(v) for v in x]
        result = []
        for i in range(N):
            interaction = self.mul(self.point(COUPLING), self.add(x[(i - 1) % N], x[(i + 1) % N]))
            growth = self.sub(
                self.add(self.point(GROWTH[i]), interaction), self.mul(self.point(SELF), x[i])
            )
            result.append(
                self.add(
                    self.add(x[i], self.mul(self.mul(self.point(TAU), x[i]), growth)), self.point(w[i])
                )
            )
        return result


def population_records(horizon):
    engine = Intervals()
    lower, upper = (np.empty((2, horizon + 1, N)) for _ in range(2))
    disturbances = np.empty((2, horizon, N))
    for k, start in enumerate((3, 8)):
        lo = hi = [Decimal(start)] * N
        for t in range(horizon + 1):
            for i in range(N):
                lower[k, t, i], upper[k, t, i] = outward(lo[i], False), outward(hi[i], True)
            if t < horizon:
                w = disturbance(k, t)
                disturbances[k, t] = list(map(float, w))
                low_image, high_image = engine.vertex_step(lo, w), engine.vertex_step(hi, w)
                lo, hi = [v[0] for v in low_image], [v[1] for v in high_image]
    return lower, upper, disturbances


def population(horizon=400):
    """Generate two disturbed ten-species trajectories and their inflated-tail bound."""
    invariant, bound = invariant_box(*DOMAIN)
    if not invariant or bound > LX or LX >= 1:
        raise ValueError("The disturbance envelope requires an invariant domain and contraction")
    lo, hi, disturbances = population_records(horizon)
    # The terminal box must be invariant for every allowed disturbance.
    A = np.zeros((N, N))
    for i in range(N):
        A[i, (i - 1) % N] = A[i, (i + 1) % N] = float(COUPLING)
    center = (
        np.rint(np.linalg.solve(float(SELF) * np.eye(N) - A, np.array(GROWTH, float)) * 65536) / 65536
    )
    left, right = center - 1 / 256, center + 1 / 256
    if not (invariant_box(left, right)[0] and np.all(lo[:, -1] >= left) and np.all(hi[:, -1] <= right)):
        left, right = DOMAIN
    raw = max(
        np.max(fractions(right) - fractions(lo[:, -1])), np.max(fractions(hi[:, -1]) - fractions(left))
    )
    required = raw + RADIUS_LIMIT * LX**horizon
    eta = F(1)
    while eta < required:
        eta *= 2
    while eta / 2 >= required:
        eta /= 2
    return Records(
        lo,
        hi,
        (F(13, 4), F(15, 2)),
        initial_box(N),
        slabs(DOMAIN, 3.25, 7.5),
        radius_limit=RADIUS_LIMIT,
        contraction=LX,
        eta=eta,
        disturbances=disturbances,
    )


def initial_box(n):
    return np.array([[[4.0] * n, [6.0] * n]])


def slabs(domain, minimum, maximum):
    """Separate lower and upper unsafe slabs, with overlaps allowed."""
    boxes = []
    for i in range(domain.shape[1]):
        if minimum is not None:
            lo, hi = domain.copy()
            hi[i] = minimum
            boxes.append([lo, hi])
        lo, hi = domain.copy()
        lo[i] = maximum
        boxes.append([lo, hi])
    return np.array(boxes)


# 3. Example 2 — controlled cell transmission model


DT = F(1, 2)
SPEED = F(1, 2)
WAVE = F(1, 2)
CAPACITY = F(5, 2)
LOW = F(1, 5)
JAM = F(10)
INPUT_LOW = (F(1, 10), F(0))
INPUT_HIGH = (CAPACITY, F(1))
POLICIES = (INPUT_HIGH, INPUT_LOW, (F(2), F(0)), (F(3, 2), F(0)))
START_LEVELS = (LOW, JAM, F(17, 2), LOW)


def _exact(value):
    if isinstance(value, F):
        return value
    if isinstance(value, (int, np.integer)):
        return F(int(value))
    return F(str(value))


def flows_exact(state, control):
    """q_0,...,q_n at an exact state; rates, before multiplication by DT."""
    x, u = list(map(_exact, state)), list(map(_exact, control))
    if not x or len(u) != 2:
        raise ValueError("Need n>=1 states and two boundary inputs")
    if any(z < F(outward(LOW, False)) or z > JAM for z in x):
        raise ValueError("State outside the outward enclosure of [0.2,10]^n")
    if any(not a <= z <= b for a, z, b in zip(INPUT_LOW, u, INPUT_HIGH)):
        raise ValueError("Control outside [0.1,2.5] x [0,1]")
    demand = [min(SPEED * z, CAPACITY) for z in x]
    supply = [min(WAVE * (JAM - z), CAPACITY) for z in x]
    return (
        [min(u[0], supply[0])]
        + [min(demand[i], supply[i + 1]) for i in range(len(x) - 1)]
        + [(1 - u[1]) * demand[-1]]
    )


def traffic_step_exact(state, control):
    state = list(map(_exact, state))
    flow = flows_exact(state, control)
    return [z + DT * (flow[i] - flow[i + 1]) for i, z in enumerate(state)]


def traffic_step(state, control):
    """Float diagnostic simulator; exact prefix generation uses step_exact."""
    x, u = np.asarray(state, dtype=float), np.asarray(control, dtype=float)
    if x.ndim != 1 or not len(x) or u.shape != (2,) or not np.all(np.isfinite(np.r_[x, u])):
        raise ValueError("Expected a finite state vector and two inputs")
    if np.any(x < float(LOW)) or np.any(x > float(JAM)):
        raise ValueError("State outside [0.2,10]^n")
    if np.any(u < [float(INPUT_LOW[0]), 0]) or np.any(u > [2.5, 1]):
        raise ValueError("Control outside [0.1,2.5] x [0,1]")
    demand = np.minimum(0.5 * x, 2.5)
    supply = np.minimum(0.5 * (10 - x), 2.5)
    flow = np.r_[min(u[0], supply[0]), np.minimum(demand[:-1], supply[1:]), (1 - u[1]) * demand[-1]]
    return x + 0.5 * (flow[:-1] - flow[1:])


def traffic(dimension=2, horizon=80, upper_only=False):
    """Four constant-policy recordings, each with T transitions."""
    records = []
    for start, policy in zip(START_LEVELS, POLICIES):
        x = [start] * dimension
        path = [tuple(x)]
        for _ in range(horizon):
            x = traffic_step_exact(x, policy)
            path.append(tuple(x))
        records.append(tuple(path))

    def enclosure(upper):
        return np.array([[[outward(v, upper) for v in x] for x in path] for path in records])

    domain = np.array([[outward(LOW, False)] * dimension, [float(JAM)] * dimension])
    unsafe = slabs(domain, None if upper_only else 1, 9)
    return Records(
        enclosure(False),
        enclosure(True),
        (LOW if upper_only else F(1), F(9)),
        initial_box(dimension),
        unsafe,
        policies=POLICIES,
        exact=tuple(records),
    )


# 4. Same-record comparison and the augmented specification (Table I)
# A pair (k,t) uses one-based record k and the samples at times t and t+1.
INPUT = ((F(3, 2), F(0)), (F(2), F(0)))


def _difference(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _side(records, record, t, lower):
    """Outward bounds on one endpoint and rigorous lower bounds on all slacks."""
    k = record - 1
    if not 0 <= k < len(records.lo) or not 0 <= t < records.horizon:
        raise ValueError("A recorded endpoint and its successor are required")

    def interval(s):
        r = records.radius_limit * (1 - records.contraction**s)
        shift = -r if lower else r
        return tuple(
            tuple(F(float(x)) + shift for x in array[k, s]) for array in (records.lo, records.hi)
        )

    point, successor = interval(t), interval(t + 1)
    if lower:
        slacks = {
            "successor": _difference(successor[0], point[1]),
            "initial_cover": tuple(4 - x for x in point[1]),
            "safe_boundary": tuple(x - records.safe[0] for x in point[0]),
        }
    else:
        slacks = {
            "successor": _difference(point[0], successor[1]),
            "initial_cover": tuple(x - 6 for x in point[0]),
            "safe_boundary": tuple(records.safe[1] - x for x in point[1]),
        }
    if records.policies:
        u = records.policies[k]
        slacks["input"] = _difference(INPUT[0], u) if lower else _difference(u, INPUT[1])
    if min(slacks["safe_boundary"]) <= 0 or any(min(row) < 0 for row in slacks.values()):
        return None
    return record, t


def endpoints(records, low, high):
    """Return a valid lower/upper pair. Record indices start at one and time starts at zero."""
    sides = _side(records, *low, True), _side(records, *high, False)
    if None in sides:
        raise ValueError("Failed endpoint, separation, coverage or input inequality")
    return sides


def prefix_states(sides):
    lengths = {}
    for k, t in sides:
        lengths[k] = max(lengths.get(k, 0), t + 2)
    return sum(lengths.values())


def search(records):
    """Exhaustive screening, minimizing prefix states among passing witnesses.

    A raw-coordinate prefilter uses exactly representable necessary bounds
    obtained from 0 <= r_t <= radius_limit. Each retained side undergoes the
    same rational tests as endpoints(). For these specifications passing lower and
    upper sides are independent: both cover [4,6]^n from their respective side
    and must allow the *whole* prescribed input interval. Therefore every pair
    of passing sides works. At fixed records the earliest passing times minimize
    the cost, including when both sides would share a prefix.
    """
    lo, hi = records.lo[:, :-1], records.hi[:, :-1]
    masks = (
        np.all((lo > float(records.safe[0])) & (hi <= float(4 + records.radius_limit)), axis=2),
        np.all((lo >= float(6 - records.radius_limit)) & (hi < float(records.safe[1])), axis=2),
    )
    accepted = []
    for lower, mask in zip((True, False), masks):
        by_record = []
        for k, row in enumerate(mask, 1):
            valid = []
            for t in np.flatnonzero(row):
                side = _side(records, k, int(t), lower)
                if side is not None:
                    valid.append(side)
            by_record.append(valid)
        accepted.append(by_record)
    return min(
        ((a[0], b[0]) for a in accepted[0] for b in accepted[1] if a and b),
        key=prefix_states,
        default=None,
    )


RADIUS = F(1, 40)
CENTERS = ((F(3), F("2.2")), (F("8.3"), F("7.5")), (F("8.2"), F("2.4")))


def _le(x, y):
    return all(a <= b for a, b in zip(x, y))


def union_area(rectangles):
    """Sum lengths of merged y-intervals on each open x-strip."""
    cuts = sorted({p[0] for box in rectangles for p in box})
    area = F(0)
    for left, right in zip(cuts, cuts[1:]):
        intervals = sorted((lo[1], hi[1]) for lo, hi in rectangles if lo[0] <= left and hi[0] >= right)
        end = None
        for low, high in intervals:
            if end is not None:
                low = max(low, end)
            if low < high:
                area += (right - left) * (high - low)
                end = high
    return area


def rectangles(data, solution, transform="reciprocal"):
    """Last matching times give the exact traffic staircase for the active pair."""
    a, b, c, _, _ = solution
    if list(np.flatnonzero(b)) != [2] or list(np.flatnonzero(c)) != [3]:
        raise ValueError("This geometry uses the upper and lower records 3 and 4")
    a, b, c = F(a), F(b[2]), F(c[3])
    upper, lower = data.exact[2:]
    values = [time_bounds(t, transform) for t in range(data.horizon)]
    if min(a + b * ALPHA + c * values[-1][0], a + c * ALPHA + b * values[-1][0]) <= 0:
        raise ValueError("Empty matches can contribute to the sublevel")
    boxes = []
    # As the lower record increases, the first feasible base gives the
    # largest rectangle at this top. Only keep changes of base.
    for top, (p_lo, p_hi) in zip(upper, values):
        for base, (q_lo, q_hi) in zip(lower, values):
            if a + b * p_lo + c * q_lo > 0:
                continue
            if a + b * p_hi + c * q_hi > 0:
                raise ArithmeticError("The time-map enclosure straddles the boundary")
            if _le(base, top) and (not boxes or boxes[-1][0] != base):
                boxes.append((base, top))
            break
    return boxes


def traffic_comparison(data, solution, boxes):
    upper, lower = data.exact[2:]
    a, b, c, _, _ = solution
    area = union_area(boxes)
    original = union_area([(lower[5], upper[0])])
    print(
        f"Traffic area: barrier {float(area):.6f} ({float(area/64):.2%}), "
        f"one box {float(original):.6f} ({float(original/64):.2%})"
    )

    # Freeze the coefficients. Use opposite corners for P and Q on each
    # added square, with the order reversed for the unsafe square.
    slacks = []
    for k, center in enumerate(CENTERS):
        lo = tuple(x - RADIUS for x in center)
        hi = tuple(x + RADIUS for x in center)
        hp, lq = (hi, lo) if k < 2 else (lo, hi)
        p = min((F(1, t + 1) for t, x in enumerate(upper[:-1]) if _le(hp, x)), default=ALPHA)
        q = min((F(1, t + 1) for t, x in enumerate(lower[:-1]) if _le(x, lq)), default=ALPHA)
        slacks.append(float(F(a) + F(b[2]) * p + F(c[3]) * q))
    print(
        "Added squares (two initial upper bounds and one unsafe lower bound):",
        ", ".join(f"{v:+.8f}" for v in slacks),
    )
    pair = []
    for s, t in ((5, 3), (11, 0)):
        endpoints(data, (4, s), (3, t))
        pair.append((lower[s], upper[t]))
    safe = 64 - (2 * RADIUS) ** 2
    print(
        f"Augmented safe area covered: barrier {float(area/safe):.2%}, "
        f"two boxes {float(union_area(pair)/safe):.2%}"
    )


# 5. Upper limits only (R3:7 and Table II)


def one_step_comparison():
    """Compare the Saoud–Arcak return test and C-SpOP on traffic record 3."""
    full = traffic(upper_only=True)
    # Preserve the specification, policy and enclosures, but pass only h and h' to fit.
    short = replace(
        full, lo=full.lo[2:3, :2], hi=full.hi[2:3, :2],
        policies=(full.policies[2],), exact=(full.exact[2][:2],),
    )
    h, successor = short.exact[0]
    floor, ceiling = short.safe
    if not (_le(successor, h) and max(h) < ceiling and _le(short.initial[0, 1], h)):
        raise ArithmeticError("The one-step return or the specification failed")
    print(f"Record 3: {tuple(map(float, h))} -> {tuple(map(float, successor))}")
    safe_area = (ceiling - floor) ** 2
    box = ((floor, floor), h)
    sa_area = union_area([box])
    print(f"Saoud–Arcak: 1 transition, area {float(sa_area):.4f} ({float(sa_area/safe_area):.2%})")
    for data, k in ((short, 0), (full, 2)):
        a, b, c, margin, _ = fit(data)
        if b[k] != 1 or np.any(c) or F(a) + ALPHA <= 0:
            raise ArithmeticError("Expected only the upper feature of record 3")
        # The sublevel of this single feature is a union of lower boxes.
        boxes = [
            ((floor, floor), x)
            for t, x in enumerate(data.exact[k][:-1])
            if F(a) + F(1, t + 1) <= 0
        ]
        if data is short and boxes != [box]:
            raise ArithmeticError("The one-step certificates differ")
        area = union_area(boxes)
        print(f"C-SpOP T={data.horizon}: {len(data.lo) * data.horizon} transition(s), "
              f"a={a:.2f}, margin {margin:.2f}, area {float(area):.4f} ({float(area/safe_area):.2%})")


# One-step specialization of Alavi, Zamani and Jafarpour, arXiv:2611.11119v1,
# Algorithm 1, equations (17)-(19), with adaptive cover refinement (Algorithm 4).


# Square shells partition [1/5,10]^2 with disjoint interiors. The first cell
# covers X0 and the last two cells cover exactly the upper-limit unsafe set.
def _cells():
    low = F(1, 5)
    yield ((low, low), (F(6), F(6)))
    for r, s in [(F(6), F(15, 2)), (F(15, 2), F(9)), (F(9), F(10))]:
        yield ((r, low), (s, s))
        yield ((low, r), (r, s))


CELLS = tuple(_cells())
GAMMA, DELTA, ETA = F(-1, 2), F(0), F(1, 2)
LIMITS = np.array([[0.1, 0.0], [2.5, 1.0]])
FD = 1e-5


def initialize(seed):
    rng = np.random.default_rng(seed)
    # Columns are the slope and intercept of each scalar head.
    return np.array(
        [
            [10.0, -rng.uniform(6.0, 7.5)],
            [rng.uniform(0.0, 0.8), rng.uniform(0.1, 1.3)],
            [rng.uniform(0.0, 0.3), rng.uniform(0.0, 0.5)],
        ]
    )


def basis(x):
    # The entire domain is positive. ReLU(max(x)/10) = max(x)/10.
    return np.array([max(x) / 10.0, 1.0])


class Queries:
    """Charge the budget for every successor, including probes and final cells."""

    def __init__(self, budget):
        self.budget = budget
        self.count = 0
        self.training_query_seconds = 0.0

    def __call__(self, phase, x, u):
        if self.count >= self.budget:
            raise RuntimeError("Transition budget exhausted")
        self.count += 1
        if phase == "check":
            return traffic_step_exact(x, u)
        start = perf_counter()
        y = traffic_step(x, u)
        self.training_query_seconds += perf_counter() - start
        return y


def loss_gradient(theta, oracle, cells=CELLS):
    """Evaluate the loss and its gradient away from gates and kinks.

    Form the input derivative by one-sided black-box differences of B(f(h,u)).
    The gate is closed only for a strictly positive lower-corner value.
    """
    bar, policy = theta[0], theta[1:]
    grad = np.zeros_like(theta)
    loss = 0.0
    # Each tuple contributes max(0, direction*(B(x)-level))^2.
    for x, direction, level in [(CELLS[0][1], 1, GAMMA), *((lo, -1, ETA) for lo, _ in CELLS[-2:])]:
        v = basis(x)
        err = max(0.0, direction * (bar @ v - float(level)))
        loss += err**2
        grad[0] += 2 * err * direction * v
    for lo, hi in cells[:-2]:
        if bar @ basis(lo) > float(DELTA):
            continue
        v = basis(hi)
        z = policy @ v
        u = np.clip(z, *LIMITS)
        successor = basis(oracle("fit", hi, u))
        output = bar @ successor
        err = max(0.0, output - float(DELTA))
        if not err:
            continue
        loss += err**2
        grad[0] += 2 * err * successor
        for j in range(2):
            if not LIMITS[0, j] < z[j] < LIMITS[1, j]:
                continue
            step = FD if u[j] + FD <= LIMITS[1, j] else -FD
            probe = u.copy()
            probe[j] += step
            shifted = bar @ basis(oracle("difference", hi, probe))
            grad[j + 1] += 2 * err * ((shifted - output) / step) * v
    return float(loss), grad


def refine(cells, rng):
    """Alg. 4. Split each unresolved cell once. Retain both unsafe cells."""
    new = []
    for lo, hi in cells[:-2]:
        j = max(range(2), key=lambda i: hi[i] - lo[i])
        r = F(rng.uniform(1.5, 2.5))
        cut = lo[j] + (hi[j] - lo[j]) / r
        upper, lower = list(hi), list(lo)
        upper[j] = lower[j] = cut
        new.extend(((lo, tuple(upper)), (tuple(lower), hi)))
    return tuple(new) + cells[-2:]


def _epoch_cost(theta, cells):
    # Reserve one successor and up to two probes per triggered cell,
    # plus an independent exact query for every cell on the current cover.
    active = sum(theta[0] @ basis(lo) <= float(DELTA) for lo, _ in cells[:-2])
    return 3 * active + len(cells)


def train(seed, oracle):
    theta = initialize(seed)
    rng = np.random.default_rng(seed + 10000)
    momentum = np.zeros_like(theta)
    cells = CELLS
    for p in range(6):
        if p:
            proposed = refine(cells, rng)
            if oracle.count + _epoch_cost(theta, proposed) > oracle.budget:
                return theta, False, cells
            cells = proposed
        for _ in range(12):
            if oracle.count + _epoch_cost(theta, cells) > oracle.budget:
                return theta, False, cells
            loss, gradient = loss_gradient(theta, oracle, cells)
            if loss == 0.0:
                return theta, True, cells
            momentum = 0.65 * momentum + gradient
            theta -= 0.06 * momentum
            theta[:, 0] = np.maximum(theta[:, 0], 0.0)
    return theta, False, cells


def neural_certificate(theta, oracle, cover=CELLS):
    """Evaluate the final sign and successor inequalities with rational arithmetic."""
    params = np.asarray(theta, dtype=float)
    if params.shape != (3, 2) or not np.all(np.isfinite(params)) or np.any(params[:, 0] < 0):
        raise ValueError("The network must have finite coefficients and nonnegative slopes")
    bar, *policy = [list(map(F, row)) for row in params.tolist()]

    def value(row, x):
        return row[0] * max(x) / 10 + row[1]

    def action(x):
        return tuple(
            min(hi, max(lo, value(row, x))) for row, lo, hi in zip(policy, INPUT_LOW, INPUT_HIGH)
        )

    init = GAMMA - value(bar, CELLS[0][1])
    unsafe = [value(bar, lo) - ETA for lo, _ in CELLS[-2:]]
    slacks = []
    for lo, hi in cover:
        u = action(hi)
        y = oracle("check", hi, u)
        antecedent = value(bar, lo)
        slack = DELTA - value(bar, y)
        if antecedent <= DELTA:
            slacks.append(slack)
    return GAMMA < DELTA < ETA and min(init, *unsafe, *slacks) >= 0


def upper_trial(method, seed, *, timings=None):
    start = perf_counter()
    if method == "records":
        data = traffic(upper_only=True)
        generated = perf_counter()
        result = fit(data, timings=timings)
        if timings is not None:
            timings.update(data_ms=1000 * (generated - start),
                           fit_ms=timings.pop("features_ms") + timings.pop("solve_ms"),
                           total_ms=1000 * (perf_counter() - start))
        return result[3] > 0, len(data.lo) * data.horizon
    oracle = Queries(method)
    theta, converged, cover = train(seed, oracle)
    trained = perf_counter()
    feasible = neural_certificate(theta, oracle, cover)
    if timings is not None:
        end = perf_counter()
        timings.update(data_ms=1000 * oracle.training_query_seconds,
                       fit_ms=1000 * (trained - start - oracle.training_query_seconds),
                       check_ms=1000 * (end - trained), total_ms=1000 * (end - start))
    return converged and feasible, oracle.count


def upper_comparison():
    """Compare the fixed traffic records to ten seeds per simulator budget."""
    print("Table II — ten identical record fits and ten training seeds per query cap")
    for method in ("records", 320, 3200):
        upper_trial(method, 100)
        passed_seeds, calls, times = [], [], []
        for seed in range(10):
            row = {}
            passed, n = upper_trial(method, seed, timings=row)
            times.append(row)
            if passed:
                passed_seeds.append(seed)
            calls.append(n)
        count = str(min(calls)) if min(calls) == max(calls) else f"{min(calls)}–{max(calls)}"
        label = "C-SpOP" if method == "records" else f"Neural K=1 (cap {method})"
        print(f"{label}: {len(passed_seeds)}/10 certified, {count} transitions")
        print_timings(times)
        if method != "records":
            print("  Certified seeds and query counts:", [(s, calls[s]) for s in passed_seeds])


# 6. Manuscript figures
def plot_traffic(data, solution, boxes):
    """Plot the two-cell sublevel, reference paths and midpoint feedback trajectories."""
    refs = data.exact[2:]
    lower, upper = solution[-1]
    action = (lower + upper) / 2
    # Partition at the exact rectangle edges for shading, without a uniform grid.
    xe, ye = [sorted({LOW, JAM, *[x[i] for box in boxes for x in box]}) for i in (0, 1)]
    inside = np.zeros((len(ye) - 1, len(xe) - 1), dtype=bool)
    for (x, y), (u, v) in boxes:
        inside[ye.index(y) : ye.index(v), xe.index(x) : xe.index(u)] = True
    xe, ye = np.array(xe, float), np.array(ye, float)
    fig, ax = plt.subplots(figsize=(6, 5.8), layout="constrained")
    for x, y, w, h in ((0.2, 0.2, 0.8, 9.8), (9, 0.2, 1, 9.8), (0.2, 0.2, 9.8, 0.8), (0.2, 9, 9.8, 1)):
        ax.add_patch(Rectangle((x, y), w, h, color="#d65f5f", alpha=0.25, lw=0))
    ax.pcolormesh(
        xe,
        ye,
        np.ma.masked_where(~inside, np.ones_like(inside, float)),
        cmap=ListedColormap(["#c9b3e0"]),
        vmin=0,
        vmax=1,
        shading="flat",
        rasterized=True,
    )
    segments = []
    for j, i in np.argwhere(inside[:, :-1] != inside[:, 1:]):
        segments.append([(xe[i + 1], ye[j]), (xe[i + 1], ye[j + 1])])
    for j, i in np.argwhere(inside[:-1] != inside[1:]):
        segments.append([(xe[i], ye[j + 1]), (xe[i + 1], ye[j + 1])])
    ax.add_collection(LineCollection(segments, colors="#75439b", linewidths=1.2))
    ax.add_patch(Rectangle((4, 4), 2, 2, facecolor="#559bd0", edgecolor="#22618e", alpha=0.35, lw=1.3))
    for k, (color, label) in enumerate((("#4b215e", "Upper reference"), ("#b25e00", "Lower reference"))):
        ref = np.array(refs[k], float)
        ax.plot(ref[:, 0], ref[:, 1], color=color, lw=1.5, label=label)
        ax.plot(*ref[0], "o", color=color, ms=5)
        ax.plot(*ref[-1], "*", color=color, ms=9)
    for start in ([4.0, 6.0], [6.0, 4.0]):
        points = [np.array(start)]
        for t in range(100):
            points.append(traffic_step(points[-1], action))
        points = np.array(points)
        ax.plot(points[:, 0], points[:, 1], color="#174f6b", lw=1, ls="--")
    handles, _ = ax.get_legend_handles_labels()
    handles = [
        Patch(facecolor="#c9b3e0", edgecolor="#75439b", label=r"$B_{\leq 0}$"),
        Patch(facecolor="#559bd0", alpha=0.5, label=r"$\mathcal{X}_0$"),
        Patch(facecolor="#d65f5f", alpha=0.35, label=r"$\mathcal{X}_u$"),
    ] + handles
    ax.legend(handles=handles, fontsize=9, loc="upper left")
    ax.set(
        xlabel=r"Cell 1 count $x_1$",
        ylabel=r"Cell 2 count $x_2$",
        xlim=(0.2, 10),
        ylim=(0.2, 10),
        aspect="equal",
    )
    ax.set_xticks([0.2, 2, 4, 6, 8, 10])
    ax.set_yticks([0.2, 2, 4, 6, 8, 10])
    ax.grid(alpha=0.15)


def plot_population(data):
    """Display the two population records and the first disturbance periods."""
    states = (data.lo + data.hi) / 2
    disturbances = data.disturbances
    colors = plt.colormaps["tab10"](np.arange(10))
    fig, axes = plt.subplots(
        2, 1, figsize=(7.2, 6), gridspec_kw={"height_ratios": [3, 1]}, layout="constrained"
    )
    ax = axes[0]
    ax.axhspan(4, 6, color="#559bd0", alpha=0.12)
    for i, color in enumerate(colors):
        for k, style in enumerate(("-", "--")):
            ax.plot(
                np.arange(states.shape[1]),
                states[k, :, i],
                color=color,
                ls=style,
                lw=1.2,
                label=f"Species {i+1}" if k == 0 else None,
            )
    ax.axhline(3.25, color="#b13e3e", ls=":", lw=1)
    ax.axhline(7.5, color="#b13e3e", ls=":", lw=1)
    ax.set(xlabel="Discrete step t", ylabel="Population", ylim=(2.9, 8.1))
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.19))
    ax.grid(alpha=0.15)
    steps = min(17, data.horizon)
    for k, style in enumerate(("-", "--")):
        axes[1].step(
            np.arange(steps),
            disturbances[k, :steps, 0] * 8192,
            where="post",
            color=("#176c9c", "#b25e00")[k],
            ls=style,
            label=f"Reference {k+1}",
        )
    axes[1].set(
        xlabel="Discrete step t (first periods)",
        ylabel=r"$8192\,w_1(t)$",
        yticks=[-1, 0, 1],
        ylim=(-1.2, 1.2),
    )
    axes[1].legend(ncol=2, fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.15)


# 7. Reporting and in-memory timing
def describe(label, solution):
    """Print the offset, feature weights, signed separation margin and control interval."""
    a, b, c, margin, interval = solution
    print(f"{label}: a={a:.10f}, margin={margin:.10f}")
    print("  b =", np.array2string(b, precision=10))
    print("  c =", np.array2string(c, precision=10))
    if interval is not None:
        print("  input bounds:", interval[0].astype(float), "to", interval[1].astype(float))


def print_timings(rows):
    print("  Medians (ms):", ", ".join(
        f"{key[:-3]} {median(r[key] for r in rows):.3f}" for key in rows[0]
    ))
    if "total_ms" in rows[0]:
        totals = [r["total_ms"] for r in rows]
        print(f"  Total range: {min(totals):.2f}–{max(totals):.2f} ms")


def pipeline_trial(generate):
    """Time the complete in-memory pipeline, excluding rendering and area calculations."""
    start = perf_counter()
    data = generate()
    row = {"data_ms": 1000 * (perf_counter() - start)}
    fit(data, timings=row)
    row["total_ms"] = 1000 * (perf_counter() - start)
    return row


def timed_call(fn):
    start = perf_counter()
    fn()
    return {"total_ms": 1000 * (perf_counter() - start)}


def trial_rows(fn):
    """One unreported warm-up followed by ten timed runs."""
    fn()
    return [fn() for _ in range(10)]


def example_timings(data, indices, generate):
    """Table I and time-map measurements. Each task has its own warm-up."""
    for label, task in [
        ("Fixed endpoints", lambda: timed_call(lambda: endpoints(data, *indices))),
        ("Endpoint search", lambda: timed_call(lambda: search(data))),
        ("Generate and fit", lambda: pipeline_trial(generate)),
    ]:
        print(label)
        print_timings(trial_rows(task))

    def measure_map(name):
        row = {}
        fit(data, name, timings=row)
        return row

    for name in TIME_MAPS:
        print(name, "(fixed records)")
        print_timings(trial_rows(lambda: measure_map(name)))
