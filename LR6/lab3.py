import csv
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from lab2 import evaluate, subset

OUT = Path("results/lab3")


def options(data):
    return [[a for a, (e, f, r, _) in enumerate(data["flats"])
             if e in entrances and low <= f <= high and rooms == r]
            for _, _, rooms, low, high, entrances in data["owners"]]


def genetic(data, start, seed, size=60, mutation=0.05, cross=0.9, elite=1,
            memory=False, steps=200, refine=None):
    rng = np.random.default_rng(seed)
    choices = options(data)
    owners = data["owners"]
    n = len(owners)
    order = sorted(range(n), key=lambda i: (owners[i][2], owners[i][5], -owners[i][1]))
    legal = [choices[i] or [-1] for i in order]
    counts = np.array(list(map(len, legal)))
    pool = np.array([a for row in legal for a in row])
    offsets = counts.cumsum()-counts
    groups = np.array([owners[i][0] for i in order])
    weights = np.array([owners[i][1] for i in order])
    areas = np.array([f[3] for f in data["flats"]] + [0])
    quotas = np.array(data["quotas"])
    population = np.tile([start.get(i, -1) for i in order], (size, 1))
    archive = population[:1].copy()
    keep = max(1, round(size*elite/100)) if elite else 0
    curve = []
    best = start.copy()
    record = evaluate(data, best)
    for step in range(steps+1):
        if step:
            tournament = rng.integers(size, size=(2, size, 3))
            selected = np.take_along_axis(tournament, scores[tournament].argmax(axis=2, keepdims=True), axis=2)
            left, right = population[selected[:, :, 0]]
            cuts = rng.integers(1, n, size=(size, 1))
            mixed = (np.arange(n) >= cuts) & (rng.random((size, 1)) < cross)
            children = np.where(mixed, right, left)
            rows, cols = np.nonzero(rng.random(children.shape) < mutation)
            children[rows, cols] = pool[offsets[cols] + (rng.random(len(cols))*counts[cols]).astype(int)]
            children[:keep] = population[ranking[:keep]]
            if memory:
                children[-len(archive):] = archive
            population = children
        if refine and step and step % 100 == 0:
            improved = refine(best)
            population[0] = [improved.get(i, -1) for i in order]
        spent = np.zeros((size, len(quotas)))
        np.add.at(spent, (np.arange(size)[:, None], groups), areas[population])
        sorted_flats = np.sort(population, axis=1)
        duplicates = ((np.diff(sorted_flats, axis=1) == 0) & (sorted_flats[:, 1:] >= 0)).sum(axis=1)
        excess = np.maximum(0, spent-quotas)
        violations = (excess > 0).sum(axis=1)
        scores = ((population >= 0)*weights).sum(axis=1) - 0.001*np.abs(quotas-spent).sum(axis=1)
        scores -= 10*duplicates + 3*excess.sum(axis=1)
        ranking = np.argsort(-scores)
        valid = ranking[(duplicates[ranking] + violations[ranking]) == 0]
        if len(valid) and scores[valid[0]] > record + 1e-9:
            best = {i: int(a) for i, a in zip(order, population[valid[0]]) if a >= 0}
            record = evaluate(data, best)
        if memory and len(valid):
            archive = np.vstack((archive, population[valid[:2]]))[-5:]
        curve.append([record, scores.mean(), scores.var(), len(valid), int(duplicates.sum()), int(violations.sum()),
                      scores[ranking[0]]])
    assert evaluate(data, best) == record
    return best, np.array(curve)


def configs():
    for size in (30, 60, 120, 240):
        yield size, 0.05, 0.9, 1, False
    for m, c in product((0.01, 0.05, 0.15), (0.6, 0.9)):
        yield 60, m, c, 1, False
    for elite in (0, 1, 5):
        yield 60, 0.05, 0.9, elite, False
    yield 60, 0.05, 0.9, 1, True


def experiment(config, seed, solve):
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True, parents=True)
    data = subset(config)
    runs, summary, solutions, histories = [], [], {}, {}
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), layout="constrained")
    for idx, params in enumerate(dict.fromkeys(configs())):
        name = f"GA{idx+1:02}"
        paths = []
        for number in range(seed, seed+10):
            start = solve(data, "greedy", number)[0]
            begin = perf_counter()
            best, path = genetic(data, start, number, *params)
            duration = perf_counter()-begin
            paths.append(path)
            solutions[f"{name}-{number}"] = best
            changes = path[10:, 0] - path[:-10, 0]
            stable = np.flatnonzero(changes < 0.01*np.abs(path[:-10, 0]))
            runs.append([name, number, evaluate(data, best), duration, len(best),
                         int(stable[0]+10) if stable.size else 200, *path[-1, 3:6].astype(int), 0])
        histories[name] = np.array(paths)
        avg = histories[name].mean(axis=0)
        final = histories[name][:, -1, 0]
        summary.append([name, *params, final.mean(), np.median(final), final.std(ddof=1),
                        final.max(), avg[-1, 3], np.mean([r[3] for r in runs[-10:]])])
        if params[0] != 60 or idx == 1 or params[-1]:
            for ax, col in zip(axes, (6, 1, 2)):
                ax.plot(avg[:, col], label=name)
        print(name, final.mean(), flush=True)
    for ax, title in zip(axes, ["Лучшая особь поколения", "Средняя приспособленность", "Дисперсия приспособленности"]):
        ax.set(xlabel="Поколение", ylabel=title)
        ax.legend(ncol=5)
        ax.grid(alpha=0.2)
    fig.savefig(OUT / "evolution.png", dpi=150)
    plt.close(fig)
    np.savez_compressed(OUT / "curves.npz", **histories)
    (OUT / "solutions.json").write_text(json.dumps(solutions))
    for file, header, rows in [
        ("runs", "id seed score seconds assigned convergence valid duplicates quota_errors best_errors", runs),
        ("summary", "id size mutation cross elite memory mean median std best valid_mean seconds", summary)]:
        with (OUT / f"{file}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(rows)
