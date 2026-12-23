"""
A planner that is allowed to see the future weather, prices and people.

No real controller can do this. It shows how much is left to win: if it barely beats the
tuned thermostat, no amount of training will either.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import benchmark as bm
from thermal_env_v2 import ThermalEnvV2, cooling_load_factor, heating_load_factor

LEVELS = 4                   # fan levels, each moves a zone by 0.5C per step
MARGIN = 0.02                # stay this far inside the comfort band
DISCOMFORT = 5.0             # cost per degree outside it, far above any energy saving
FOLLOW = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)   # how closely to follow the ideal path


class FixedPlan:
    """Plays back planned heating and cooling, with the thermostat's rules for the air."""

    def __init__(self, plans):
        self.plans = plans   # episodes x steps x zones, positive heats, negative cools

    def reset(self, n):
        assert n == len(self.plans)
        self.t = 0

    def __call__(self, obs):
        action = bm.air_rules(np.asarray(obs), vent_co2=950, purify_aqi=45)
        level = self.plans[:, self.t]
        action[:, :3] = np.where(level < 0, 1, np.where(level > 0, 2, 0))
        action[:, 3:6] = np.maximum(np.abs(level) - 1, 0)
        self.t += 1
        return action


def forecast(sim, seed, steps):
    """The weather, prices and people of one episode. These never depend on the controller."""
    env = bm.SIMS[sim]("nominal", seed)
    env.reset(seed=seed)
    start = env.indoor_temps.copy(), env.battery_level / 10
    rows = []
    for _ in range(steps):
        env.step([0] * 9)
        rows.append((env.outdoor_temp, env.solar_gen, env.energy_price, env.occupancy))
    return (*start, *np.array(rows, dtype=float).T)


def plan(sim, seed, steps):
    """Fan levels per step and zone for one episode. Positive heats, negative cools.

    First the problem is solved with fractional fan levels, which gives an ideal temperature
    path and the value of electricity at each step. Then each zone gets its best whole levels
    near that path. How closely to follow it is settled by trying each in the simulator.
    """
    temps, battery, outdoor, solar, price, people = forecast(sim, seed, steps)
    v2 = issubclass(bm.SIMS[sim], ThermalEnvV2)
    cool_load = cooling_load_factor(outdoor) if v2 else np.ones(steps)
    heat_load = heating_load_factor(outdoor) if v2 else np.ones(steps)
    value, path = ideal(temps, battery, outdoor, solar, price, people, cool_load, heat_load)
    plans = [np.stack([zone_levels(temps[z], path[:, z], follow, value, outdoor, people, cool_load, heat_load)
                       for z in range(3)], axis=1) for follow in FOLLOW]
    return max(plans, key=lambda p: bm.score(bm.run(FixedPlan(p[None]), seeds=[seed], steps=steps, sim=sim)))


def band(people):
    return np.where(people > 0, bm.COMFORT[0] + MARGIN, 16.2), np.where(people > 0, bm.COMFORT[1] - MARGIN, 29.8)


def ideal(temps, battery, outdoor, solar, price, people, cool_load, heat_load):
    """Linear program with fractional fan levels: the value of electricity and the temperatures at each step."""
    steps, n = len(outdoor), 15
    # Per step: 3 cool levels, 3 heat levels, 3 temperatures, 3 degrees outside the band, grid, battery, spilled
    at = lambda t, k: n * t + k
    low, high = band(people)
    cost, bounds = np.zeros(n * steps), [(0, None)] * (n * steps)
    eq, eq_rhs, ub, ub_rhs = [], [], [], []
    for t in range(steps):
        cost[at(t, 12)] = price[t]
        bounds[at(t, 13)] = (0, 10)
        for z in range(3):
            cool, heat, temp, out = at(t, z), at(t, 3 + z), at(t, 6 + z), at(t, 9 + z)
            bounds[cool] = bounds[heat] = (0, LEVELS)
            bounds[temp], cost[out] = (None, None), DISCOMFORT
            row = {temp: 1.0, cool: 0.5, heat: -0.5}
            rhs = 0.05 * outdoor[t] + 0.1 * people[t]
            if t:
                row[at(t - 1, 6 + z)] = -0.95
            else:
                rhs += 0.95 * temps[z]
            eq.append(row); eq_rhs.append(rhs)
            ub += [{temp: -1.0, out: -1.0}, {temp: 1.0, out: -1.0}]
            ub_rhs += [-low[t], high[t]]
    for t in range(steps):  # grid + solar + drawn from battery = load + spilled
        row = {at(t, 12): 1.0, at(t, 13): -1.0, at(t, 14): -1.0}
        row.update({at(t, z): -cool_load[t] for z in range(3)})
        row.update({at(t, 3 + z): -heat_load[t] for z in range(3)})
        if t:
            row[at(t - 1, 13)] = 1.0
        eq.append(row); eq_rhs.append(-solar[t] - (0 if t else battery))
    cost[at(steps - 1, 13)] -= price.mean()  # same battery rule as the score

    def matrix(rows):
        r, c, v = zip(*[(i, col, val) for i, row in enumerate(rows) for col, val in row.items()])
        return coo_matrix((v, (r, c)), shape=(len(rows), n * steps)).tocsr()

    result = linprog(cost, matrix(ub), ub_rhs, matrix(eq), eq_rhs, bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"No plan found: {result.message}")
    return np.maximum(result.eqlin.marginals[-steps:], 0), result.x.reshape(steps, n)[:, 6:9]


def zone_levels(temp, path, follow, value, outdoor, people, cool_load, heat_load):
    """Exact best whole fan levels for one zone, by working backwards from the end."""
    grid = np.arange(14.0, 36.0, 0.02)
    choices = np.arange(-LEVELS, LEVELS + 1)
    low, high = band(people)

    def options(temps, t, future):
        after = np.add.outer(0.5 * choices, 0.95 * temps + 0.05 * outdoor[t] + 0.1 * people[t])
        away = np.maximum(0, np.maximum(low[t] - after, after - high[t]))
        load = np.where(choices < 0, -choices * cool_load[t], choices * heat_load[t])
        now = value[t] * load.reshape(-1, *[1] * np.ndim(temps)) + DISCOMFORT * (away + (away > 0))
        now = now + follow * (after - path[t]) ** 2
        return after, now + np.interp(after, grid, future)

    futures = [np.zeros(len(grid))]
    for t in reversed(range(1, len(outdoor))):
        futures.append(options(grid, t, futures[-1])[1].min(axis=0))
    levels = []
    for t, future in enumerate(reversed(futures)):
        after, total = options(np.float64(temp), t, future)
        best = int(np.argmin(total))
        temp = after[best]
        levels.append(choices[best])
    return np.array(levels)


def planner(sim, seeds, steps=bm.EPISODE_STEPS, workers=bm.WORKERS):
    jobs = [sim] * len(seeds), list(seeds), [steps] * len(seeds)
    if workers == 1:
        return FixedPlan(np.stack(list(map(plan, *jobs))))
    with ProcessPoolExecutor(workers) as pool:
        return FixedPlan(np.stack(list(pool.map(plan, *jobs))))


def main():
    parser = argparse.ArgumentParser(description="How much could a perfect controller save over the tuned thermostat?")
    parser.add_argument("--sim", nargs="*", choices=list(bm.SIMS), default=list(bm.SIMS))
    args = parser.parse_args()
    for sim in args.sim:
        setting = bm.tune(bm.Thermostat, bm.thermostat_settings(sim), sim)
        rows = {"Tuned thermostat": bm.run(bm.Thermostat(**setting), seeds=bm.VAL_SEEDS, sim=sim),
                "Planner": bm.run(planner(sim, bm.VAL_SEEDS), seeds=bm.VAL_SEEDS, sim=sim)}
        print(f"\nSimulator {sim}, validation seeds. Thermostat: {setting}")
        for name, r in rows.items():
            print(f"  {name:<17} cost/day {r.cost_day.mean():6.2f}  comfort {r.comfort_pct.mean():6.2f}%  "
                  f"misses limits by {bm.violation(r):.2f}")
        a, b = rows["Tuned thermostat"].cost_day, rows["Planner"].cost_day
        lo, hi = bm.paired_ci(a, b)
        print(f"  Left to win: {a.mean() - b.mean():.2f} per day [{lo:.2f}, {hi:.2f}], "
              f"{100 * (a.mean() - b.mean()) / a.mean():.0f}% of the thermostat's cost", flush=True)


if __name__ == "__main__":
    main()
