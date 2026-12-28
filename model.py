"""University cafeteria lunch rush: discrete-event model (SimPy).

Each student: arrive -> queue -> food station -> queue -> cashier -> leave.
A student who finds MAX_QUEUE people waiting for food leaves at once (balking).
Staggered breaks: half of the break crowd comes STAGGER minutes later.
Time unit is minutes; t = 0 is 11:30.
"""
import random
import statistics
from dataclasses import dataclass

import simpy

# Arrival rate (students per minute): (start, end, rate). These are assumptions.
ARRIVALS = [(0, 30, 2.0), (30, 60, 7.0), (60, 90, 4.0), (90, 150, 2.0)]
BASE_RATE = 2.0         # normal traffic; anything above it is the break crowd
CLOSE = 150             # no new arrivals after 14:00
MAX_QUEUE = 15          # balking: leave if this many are waiting (assumption)
STAGGER = 30            # minutes between the two break groups
WINDOW = 30             # the day is checked in half-hour windows
MEAN_FOOD = 1.0         # minutes at a food station (exponential)
MEAN_PAY = 0.6          # minutes at a cashier (exponential)
TARGET = 5.0            # worst half-hour mean wait must not exceed this, minutes
MAX_LOST = 5.0          # students who leave must not exceed this, percent
REPS = 30
T_95 = 2.045            # Student t, 95 %, REPS - 1 = 29 degrees of freedom
BASE_SEED = 1000


@dataclass
class Student:
    arrive: float
    food_need: float        # service times are drawn on arrival, so every
    pay_need: float         # staffing level sees exactly the same students
    food_start: float = 0.0
    food_end: float = 0.0
    pay_start: float = 0.0
    pay_end: float = 0.0
    balked: bool = False    # left because the food queue was too long
    station: int = 0        # which server, used by the animation
    till: int = 0

    @property
    def wait(self):
        """Total time spent queueing (service time not included)."""
        return (self.food_start - self.arrive) + (self.pay_start - self.food_end)


def rate_at(t, schedule):
    return next((rate for start, end, rate in schedule if start <= t < end), 0.0)


def staggered(offset=STAGGER, schedule=ARRIVALS):
    """Move half of the break crowd (rate above BASE_RATE) `offset` minutes later.

    The expected number of students stays the same.
    """
    edges = sorted({e for a, b, _ in schedule for e in (a, b, a + offset, b + offset)
                    if e <= CLOSE})

    def crowd(t):
        return max(rate_at(t, schedule) - BASE_RATE, 0.0)

    return [(a, b, BASE_RATE + 0.5 * crowd(a) + 0.5 * crowd(a - offset))
            for a, b in zip(edges, edges[1:])]


def arrival_times(rng, schedule, close):
    """Non-homogeneous Poisson process by thinning (Lewis & Shedler)."""
    peak_rate = max(rate for _, _, rate in schedule)
    t = 0.0
    while True:
        t += rng.expovariate(peak_rate)
        if t >= close:
            return
        if rng.random() < rate_at(t, schedule) / peak_rate:
            yield t


def visit(env, s, stations, tills, max_queue):
    if len(stations.get_queue) >= max_queue:
        s.balked = True
        return
    s.station = yield stations.get()        # a Store of free servers = FIFO queue
    s.food_start = env.now
    yield env.timeout(s.food_need)
    s.food_end = env.now
    stations.put(s.station)

    s.till = yield tills.get()
    s.pay_start = env.now
    yield env.timeout(s.pay_need)
    s.pay_end = env.now
    tills.put(s.till)


def simulate(n_stations, n_tills, seed, schedule=ARRIVALS, close=CLOSE,
             max_queue=MAX_QUEUE):
    """One replication. Returns all students; each is served or has balked."""
    # Independent random streams (common random numbers across scenarios).
    arrive_rng, food_rng, pay_rng = (random.Random(f"{seed}-{k}") for k in "afp")
    env = simpy.Environment()
    stations, tills = simpy.Store(env), simpy.Store(env)
    stations.items = list(range(n_stations))
    tills.items = list(range(n_tills))
    students = []

    def source():
        for t in arrival_times(arrive_rng, schedule, close):
            yield env.timeout(t - env.now)
            s = Student(t, food_rng.expovariate(1 / MEAN_FOOD),
                        pay_rng.expovariate(1 / MEAN_PAY))
            students.append(s)
            env.process(visit(env, s, stations, tills, max_queue))

    env.process(source())
    env.run()           # runs until the last student has paid
    return students


def run_metrics(students, n_stations, n_tills):
    served = [s for s in students if not s.balked]
    waits = sorted(s.wait for s in served)
    windows = {}
    for s in served:
        windows.setdefault(int(s.arrive // WINDOW), []).append(s.wait)
    end = max(s.pay_end for s in served)
    return {
        "arrived": len(students),
        "lost_pct": 100 * (len(students) - len(served)) / len(students),
        "mean_wait": statistics.fmean(waits),
        "worst_wait": max(statistics.fmean(w) for w in windows.values()),
        "p95_wait": waits[int(0.95 * (len(waits) - 1))],
        "station_util": sum(s.food_need for s in served) / (n_stations * end),
        "till_util": sum(s.pay_need for s in served) / (n_tills * end),
    }


def confidence(values, t=T_95):
    """Mean and 95 % confidence half-width."""
    half = t * statistics.stdev(values) / len(values) ** 0.5
    return statistics.fmean(values), half


def replicate(n_stations, n_tills, schedule=ARRIVALS, max_queue=MAX_QUEUE):
    """REPS independent runs. Returns {metric: (mean, half_width)}."""
    runs = [run_metrics(simulate(n_stations, n_tills, BASE_SEED + i, schedule,
                                 max_queue=max_queue), n_stations, n_tills)
            for i in range(REPS)]
    return {k: confidence([r[k] for r in runs]) for k in runs[0]}


def meets_target(summary):
    """Both conditions, using the upper end of each 95 % CI."""
    return (sum(summary["worst_wait"]) <= TARGET
            and sum(summary["lost_pct"]) <= MAX_LOST)
