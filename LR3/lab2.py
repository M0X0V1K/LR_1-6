import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

STEPS = 10000
OUT = Path("results/lab2")


def subset(config):
    raw = Path("results/data.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "18567ffdf51e657e3bf47a042785f88f6142aeca9f5a34b4849a9354239ef777":
        raise ValueError("Для ЛР 2 нужен исходный results/data.json варианта 1")
    if config != {"variant": 1, "budget": 31700, "owners": 256, "data_seed": 42}:
        raise ValueError("Выберите исходную конфигурацию варианта 1")
    data = json.loads(raw)
    flats = [i for i, f in enumerate(data["flats"]) if f[0] in (1, 2, 4)]
    owners = [i for i, p in enumerate(data["owners"]) if p[0] in (0, 3, 4, 5, 6)]
    return dict(flats=[data["flats"][i] for i in flats],
                owners=[data["owners"][i] for i in owners],
                quotas=[q if i in (0, 3, 4, 5, 6) else 0 for i, q in enumerate(data["quotas"])],
                flat_ids=flats, owner_ids=owners, source_sha256=digest)


def evaluate(data, solution):
    spent = [0] * len(data["quotas"])
    weight = 0
    assert len(set(solution.values())) == len(solution)
    for i, a in solution.items():
        group, w, rooms, low, high, entrances = data["owners"][i]
        entrance, floor, count, area = data["flats"][a]
        assert entrance in entrances and low <= floor <= high and rooms == count
        spent[group] += area
        weight += w
    assert all(s <= q for s, q in zip(spent, data["quotas"]))
    return round(weight - 0.001 * (sum(data["quotas"]) - sum(spent)), 3)


def search(data, start, seed, tenure, sample, factor, alpha, steps=STEPS, refine=None):
    rng = random.Random(seed)
    current = start.copy()
    best = current.copy()
    occupied = set(current.values())
    areas = [f[3] for f in data["flats"]]
    groups = [p[0] for p in data["owners"]]
    left = data["quotas"].copy()
    pairs = []
    for i, a in current.items():
        left[groups[i]] -= areas[a]
        _, _, rooms, low, high, entrances = data["owners"][i]
        for b, (e, floor, count, _) in enumerate(data["flats"]):
            if e in entrances and low <= floor <= high and count == rooms:
                pairs.append((i, b))
    gains = [areas[b] - areas[current[i]] for i, b in pairs
             if b not in occupied and 0 < areas[b] - areas[current[i]] <= left[groups[i]]]
    temperature = factor * (mean(gains) if gains else 1)
    tabu = {}
    score = record = 0
    initial = evaluate(data, start)
    curve = [initial]
    for step in range(1, steps + 1):
        move = None
        seen = set()
        for attempt in range(50 * sample):
            i, b = rng.choice(pairs)
            if b in occupied or (i, b) in seen:
                continue
            delta = areas[b] - areas[current[i]]
            if delta > left[groups[i]]:
                continue
            seen.add((i, b))
            if tabu.get((i, b), 0) >= step and score + delta <= record:
                continue
            if move is None or delta > move[0]:
                move = (delta, i, b)
            if len(seen) >= sample:
                break
        if move is not None:
            delta, i, b = move
            if tenure or delta >= 0 or rng.random() < math.exp(delta / temperature):
                old = current[i]
                if tenure:
                    tabu[i, old] = step + tenure
                occupied.remove(old)
                occupied.add(b)
                current[i] = b
                left[groups[i]] -= delta
                score += delta
                if score > record:
                    best = current.copy()
                    record = score
        if refine and step % 100 == 0:
            improved = refine(best)
            if improved != best:
                current = improved.copy()
                best = improved.copy()
                occupied = set(current.values())
                left = data["quotas"].copy()
                for owner, flat in current.items():
                    left[groups[owner]] -= areas[flat]
                score = record = round((evaluate(data, best)-initial)*1000)
                tabu.clear()
        temperature = max(1e-12, temperature * alpha)
        curve.append(round(initial + record / 1000, 3))
    assert evaluate(data, best) == curve[-1]
    return best, curve


def experiment(config, seed, solve):
    data = subset(config)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data.json").write_text(json.dumps(data))
    configs = [(k, n, 0, 1) for k in (5, 10, 20) for n in (3, 10)]
    configs += [(0, 1, t, a) for t in (10, 100, 1000) for a in (0.90, 0.95, 0.99)]
    rows = []
    curves = {}
    solutions = {}
    for number in range(seed, seed + 10):
        begin = perf_counter()
        start = solve(data, "greedy", number)[0]
        elapsed = perf_counter() - begin
        base = evaluate(data, start)
        rows.append(("greedy", number, len(start), base, elapsed, 0))
        curves.setdefault("greedy", []).append([base] * (STEPS + 1))
        solutions[f"greedy-{number}"] = start
        for k, n, t, alpha in configs:
            name = f"tabu-{k}-{n}" if k else f"sa-{t}-{alpha}"
            begin = perf_counter()
            best, curve = search(data, start, number, k, n, t, alpha)
            elapsed = perf_counter() - begin
            rows.append((name, number, len(best), curve[-1], elapsed, 0))
            curves.setdefault(name, []).append(curve)
            solutions[f"{name}-{number}"] = best
        print("seed", number, flush=True)
    (OUT / "solutions.json").write_text(json.dumps(solutions))
    with (OUT / "runs.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "seed", "assigned", "score", "seconds", "violations"])
        writer.writerows(rows)
    report(rows, curves)


def report(rows, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import gzip

    with gzip.open(OUT / "curves.json.gz", "wt") as file:
        json.dump(curves, file)
    record = max(r[3] for r in rows)
    averages = {}
    with (OUT / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "mean", "median", "std", "best", "hit_rate", "seconds", "violations"])
        for name, paths in curves.items():
            scores = [p[-1] for p in paths]
            averages[name] = mean(scores)
            seconds = mean(r[4] for r in rows if r[0] == name)
            writer.writerow([name, mean(scores), median(scores), round(stdev(scores), 6),
                             max(scores), scores.count(record) / len(scores), round(seconds, 5), 0])
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    for prefix, color in zip(["greedy", "tabu", "sa"], ["#455667", "#007f78", "#bf5512"]):
        name = max((key for key in curves if key.startswith(prefix)), key=averages.get)
        x = list(range(0, STEPS + 1, 10))
        points = [[path[j] for path in curves[name]] for j in x]
        y = [mean(values) for values in points]
        error = [2.262 * stdev(values) / math.sqrt(10) for values in points]
        ax.plot(x, y, color=color, label=name)
        ax.fill_between(x, [v-e for v, e in zip(y, error)], [v+e for v, e in zip(y, error)],
                        color=color, alpha=0.15)
    ax.set(xlabel="Итерация", ylabel="Среднее лучшее значение F",
           title="Распределение квартир • 10 запусков, 95%-е доверительные интервалы")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(OUT / "convergence.png", dpi=160)
    plt.close(fig)
