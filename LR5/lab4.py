import csv
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

OUT = Path("results/lab4")
BOUNDS = {"Sphere": (-5.12, 5.12), "Rastrigin": (-5.12, 5.12), "Rosenbrock": (-5, 10)}
METHODS = ["PSO", "ACO", "GWO", "GSA"]


def objective(name, x):
    if name == "Sphere":
        return (x*x).sum(axis=1)
    if name == "Rastrigin":
        return (x*x + 10*(1 - np.cos(2*np.pi*x))).sum(axis=1)
    return (100*(x[:, 1:] - x[:, :-1]**2)**2 + (1 - x[:, :-1])**2).sum(axis=1)


class Swarm:
    def __init__(self, method, seed, dimension=10):
        self.method = method
        self.rng = np.random.default_rng(seed)
        self.shape = (30, dimension)

    def minimize(self, function, low, high, steps):
        rng = self.rng
        x = rng.uniform(low, high, self.shape)
        v = np.zeros_like(x)
        limit = 0.2 * (high - low)
        personal = x.copy()
        scores = np.full(30, np.inf)
        tau = np.ones((self.shape[1], 50))
        record = np.inf
        curve = []
        for step in range(steps):
            progress = step / max(1, steps - 1)
            if self.method == "ACO":
                cumulative = tau.cumsum(axis=1)
                draws = rng.random(self.shape) * cumulative[:, -1]
                levels = (draws[:, :, None] > cumulative).sum(axis=2)
                x = low + (high - low)*levels/49
            values = function(x)
            first = values.argmin()
            if values[first] < record:
                record = values[first]
                best = x[first].copy()
            if step < 100 or (step + 1) % 100 == 0 or step == steps - 1:
                curve.append((step + 1, float(record)))
            if self.method == "PSO":
                mask = values < scores
                personal[mask] = x[mask]
                scores[mask] = values[mask]
                v = (0.9 - 0.5*progress)*v + 2*rng.random(self.shape)*(personal-x)
                v += 2*rng.random(self.shape)*(best-x)
                x += np.clip(v, -limit, limit)
            elif self.method == "ACO":
                tau *= 0.9
                tau += 0.0001
                elite = levels[values.argsort()[:5]]
                np.add.at(tau, (np.arange(self.shape[1]), elite), 1)
            elif self.method == "GWO":
                leaders = x[values.argsort()[:3], None, :]
                a = 2*(1-progress)*(2*rng.random((3, *self.shape))-1)
                c = 2*rng.random((3, *self.shape))
                x = (leaders - a*np.abs(c*leaders-x)).mean(axis=0)
            else:
                mass = values.max() - values + 1e-14
                mass /= mass.sum()
                norm = (x*x).sum(axis=1)
                distance2 = norm[:, None] + norm - 2*(x @ x.T)
                attraction = rng.random((30, 30))*mass / (np.maximum(distance2, 0) + 1e-4)**1.5
                np.fill_diagonal(attraction, 0)
                acceleration = attraction @ x - attraction.sum(axis=1, keepdims=True)*x
                v = rng.random(self.shape)*v + 100*np.exp(-20*progress)*acceleration
                x += np.clip(v, -limit, limit)
            x = np.clip(x, low, high)
        return best, float(record), curve


def benchmark(args):
    method, name, seed = args
    start = perf_counter()
    x, score, curve = Swarm(method, seed).minimize(lambda x: objective(name, x), *BOUNDS[name], 10000)
    assert np.isclose(objective(name, x[None])[0], score)
    return method, name, seed, score, perf_counter()-start, curve


def experiment(config, seed, solve):
    from tuning import tune
    OUT.mkdir(exist_ok=True, parents=True)
    for name in BOUNDS:
        point = np.ones((1, 10)) if name == "Rosenbrock" else np.zeros((1, 10))
        assert objective(name, point)[0] == 0
    tasks = product(METHODS, BOUNDS, range(seed, seed+30))
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = []
        for row in pool.map(benchmark, tasks):
            results.append(row)
            if len(results) % 30 == 0:
                print(row[:2], len(results), flush=True)
    with (OUT / "runs.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "function", "seed", "minimum", "seconds"])
        writer.writerows(r[:5] for r in results)
    (OUT / "curves.json").write_text(json.dumps([r[5] for r in results]))
    summarize(results)
    tune(config, seed, Swarm, OUT)


def deviation(values):
    scale = np.max(np.abs(values), axis=0)
    safe = np.where(scale == 0, 1, scale)
    return (values/safe).std(axis=0, ddof=1)*scale


def summarize(results):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), layout="constrained")
    with (OUT / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["function", "method", "mean", "median", "std", "success", "seconds", "ci95"])
        for ax, name in zip(axes, BOUNDS):
            for method in METHODS:
                rows = [r for r in results if r[:2] == (method, name)]
                values = np.array([r[3] for r in rows])
                paths = np.array([r[5] for r in rows])
                avg = paths[:, :, 1].mean(axis=0)
                err = 2.045*deviation(paths[:, :, 1])/np.sqrt(len(rows))
                writer.writerow([name, method, values.mean(), np.median(values), deviation(values),
                                 (values <= 1e-4).mean(), np.mean([r[4] for r in rows]), err[-1]])
                steps = paths[0, :, 0]
                ax.loglog(steps, np.maximum(avg, 1e-16), label=method)
                ax.fill_between(steps, np.maximum(avg-err, 1e-16), np.maximum(avg+err, 1e-16), alpha=0.1)
            ax.set(title=name, xlabel="Итерация", ylabel="Средний минимум f")
            ax.legend(ncol=4)
            ax.grid(alpha=0.2)
    fig.savefig(OUT / "convergence.png", dpi=150)
    plt.close(fig)
