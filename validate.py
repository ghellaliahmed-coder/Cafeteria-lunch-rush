"""Verification and validation checks. Run: python validate.py"""
import math
import statistics

from model import (ARRIVALS, MEAN_FOOD, MEAN_PAY, confidence, replicate,
                   simulate, staggered)

NO_BALK = 10**9


def erlang_c_wq(lam, mean_service, c):
    """Mean queue wait of an M/M/c queue."""
    a = lam * mean_service
    rho = a / c
    tail = a ** c / (math.factorial(c) * (1 - rho))
    p_wait = tail / (sum(a ** k / math.factorial(k) for k in range(c)) + tail)
    return p_wait / (c / mean_service - lam)


def mmck(lam, mean_service, c, k):
    """(P(blocked), mean queue wait) of an M/M/c/K queue; K = servers + places."""
    a = lam * mean_service
    terms = [a ** n / math.factorial(n) if n <= c else
             a ** n / (math.factorial(c) * c ** (n - c)) for n in range(k + 1)]
    p = [x / sum(terms) for x in terms]
    lq = sum((n - c) * p[n] for n in range(c, k + 1))
    return p[k], lq / (lam * (1 - p[k]))


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return ok


def main():
    results = []

    # 1. Conservation: every student who arrives is served, in the right order.
    students = simulate(8, 5, seed=1, max_queue=NO_BALK)
    results.append(check("event order for every student", all(
        s.arrive <= s.food_start <= s.food_end <= s.pay_start <= s.pay_end
        for s in students), f"({len(students)} students)"))

    # 2. Arrival generator matches the area under the rate curve.
    expected = sum((b - a) * r for a, b, r in ARRIVALS)
    mean, half = replicate(8, 5)["arrived"]
    results.append(check("mean arrivals vs theory",
                         abs(mean - expected) <= 2 * half,
                         f"sim {mean:.1f} +/- {half:.1f}, theory {expected:.0f}"))

    # 3. Extreme condition: with huge staffing nobody waits.
    results.append(check("no waiting with 200 servers",
                         max(s.wait for s in simulate(200, 200, seed=1)) == 0
                         and not any(s.balked for s in simulate(200, 200, seed=1))))

    # 4. Same seed gives the same run.
    results.append(check("reproducible with a fixed seed",
                         simulate(8, 5, seed=7) == simulate(8, 5, seed=7)))

    # 5. Staggering moves students, it does not remove them.
    area = sum((b - a) * r for a, b, r in staggered())
    results.append(check("staggering keeps the expected total",
                         math.isclose(area, expected),
                         f"{area:.0f} vs {expected:.0f}"))

    # 6. Constant arrivals: two M/M/c queues in tandem (Jackson network).
    lam, c_food, c_pay, close, warm = 4.0, 5, 3, 20000, 1000
    food, pay = [], []
    for seed in range(10):
        run = [s for s in simulate(c_food, c_pay, seed, [(0, close, lam)], close,
                                   NO_BALK)
               if s.arrive > warm]
        food.append(statistics.fmean(s.food_start - s.arrive for s in run))
        pay.append(statistics.fmean(s.pay_start - s.food_end for s in run))
    for name, values, mean_s, c in (("food queue", food, MEAN_FOOD, c_food),
                                    ("cashier queue", pay, MEAN_PAY, c_pay)):
        mean, half = confidence(values, t=2.262)    # 9 degrees of freedom
        theory = erlang_c_wq(lam, mean_s, c)
        error = abs(mean - theory) / theory
        results.append(check(f"M/M/{c} {name} wait", error < 0.05,
                             f"sim {mean:.3f} +/- {half:.3f}, theory "
                             f"{theory:.3f}, error {error:.1%}"))

    # 7. Balking: the food stage alone is an M/M/c/K queue.
    lam, c_food, places = 5.0, 5, 5
    lost, waits = [], []
    for seed in range(10):
        run = [s for s in simulate(c_food, 50, seed, [(0, close, lam)], close,
                                   places) if s.arrive > warm]
        lost.append(statistics.fmean(s.balked for s in run))
        waits.append(statistics.fmean(s.food_start - s.arrive
                                      for s in run if not s.balked))
    blocked, wq = mmck(lam, MEAN_FOOD, c_food, c_food + places)
    for name, values, theory in (("lost share", lost, blocked),
                                 ("food queue wait", waits, wq)):
        mean, half = confidence(values, t=2.262)
        error = abs(mean - theory) / theory
        results.append(check(f"M/M/{c_food}/{c_food + places} {name}", error < 0.05,
                             f"sim {mean:.3f} +/- {half:.3f}, theory "
                             f"{theory:.3f}, error {error:.1%}"))

    print(f"{sum(results)}/{len(results)} checks passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
