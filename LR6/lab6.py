import csv
import json
import math
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

from lab2 import evaluate, subset
from lab3 import options
from lab5 import neighbors

OUT = Path("results/lab6")
METHODS = ["greedy", "tabu", "sa", "ga", "local"]


def choose(counts, rewards):
    for method in METHODS:
        if not counts[method]:
            return method
    total = sum(counts.values())
    return max(METHODS, key=lambda m: rewards[m]/counts[m] + math.sqrt(2*math.log(total)/counts[m]))


def session(data, start, seed, policy, blocks=400):
    rng = random.Random(seed)
    legal = options(data)
    graph = neighbors(data)
    areas = [f[3] for f in data["flats"]]
    owners = data["owners"]
    order = sorted(range(len(owners)), key=lambda i: (-owners[i][1], len(legal[i])))
    counts = dict.fromkeys(METHODS, 0)
    rewards = dict.fromkeys(METHODS, 0.0)
    best = start.copy()
    record = evaluate(data, best)
    log = []
    for block in range(blocks):
        method = choose(counts, rewards) if policy == "ucb" else policy
        previous = record
        current = best.copy()
        value = record
        tabu = {}
        population = [(value, current.copy())]
        improvements = 0
        for step in range(50):
            if method == "ga":
                parent = max(rng.choices(population, k=3), key=lambda p: p[0])[1]
                other = rng.choice(population)[1]
                cut = rng.randrange(1, len(owners))
                child = {i: a for i, a in parent.items() if i < cut}
                occupied = set(child.values())
                child.update({i: a for i, a in other.items() if i >= cut and a not in occupied})
            else:
                child = current.copy()
            occupied = set(child.values())
            if method == "greedy":
                candidates = [i for i in order if i not in child] + list(child)
            else:
                candidates = rng.sample(order, len(order))
            for i in candidates:
                if method == "local":
                    if i not in child:
                        continue
                    choices = graph[i, child[i]]
                else:
                    choices = legal[i]
                free = [a for a in choices if a not in occupied and tabu.get((i, a), -1) < step]
                if free:
                    child[i] = max(free, key=areas.__getitem__) if method == "greedy" else rng.choice(free)
                    break
            spent = [0]*len(data["quotas"])
            weight = 0
            for j, a in child.items():
                group, w = owners[j][:2]
                spent[group] += areas[a]
                weight += w
            score = round(weight - 0.001*(sum(data["quotas"])-sum(spent)), 3)
            if any(s > q for s, q in zip(spent, data["quotas"])):
                continue
            if method == "ga":
                population.append((score, child))
                population.sort(key=lambda p: p[0], reverse=True)
                population = population[:10]
            accept = score > value or method == "tabu"
            if method == "sa" and score <= value:
                accept = rng.random() < math.exp((score-value)/(0.05*0.93**step))
            if accept:
                if method == "tabu" and i in current:
                    tabu[i, current[i]] = step+5
                current, value = child, score
            if score > record:
                best, record = child.copy(), score
                improvements += 1
        gain = round(record-previous, 3)
        counts[method] += 1
        rewards[method] += gain
        log.append(dict(seed=seed, policy=policy, method=method, evaluations=50, used=(block+1)*50,
                        gain=gain, improvements=improvements, score=record))
    assert evaluate(data, best) == record
    return best, log


def experiment(config, seed, solve):
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True, parents=True)
    data = subset(config)
    rows, solutions, budget = [], {}, []
    with (OUT / "session.jsonl").open("w") as file:
        for number in range(seed, seed+10):
            start = solve(data, "greedy", number)[0]
            for policy in METHODS + ["ucb"]:
                begin = perf_counter()
                best, log = session(data, start, number, policy)
                elapsed = perf_counter()-begin
                solutions[f"{policy}-{number}"] = best
                for event in log:
                    print(json.dumps(event), file=file)
                rows.append([policy, number, evaluate(data, start), evaluate(data, best), elapsed, len(best)])
                if policy == "ucb":
                    for method in METHODS:
                        part = [r for r in log if r["method"] == method]
                        budget.append([number, method, 50*len(part), round(sum(r["gain"] for r in part), 3)])
                    if number == seed:
                        trace = log
            print(number, flush=True)
    (OUT / "solutions.json").write_text(json.dumps(solutions))
    summary = []
    for method in METHODS + ["ucb"]:
        group = [r for r in rows if r[0] == method]
        summary.append([method, mean(r[3] for r in group), max(r[3] for r in group),
                        mean(r[4] for r in group), mean(r[3]-r[2] for r in group)])
    for name, header, values in [("runs", "method seed initial score seconds assigned", rows),
                                 ("summary", "method mean best seconds gain", summary),
                                 ("budget", "seed method evaluations gain", budget)]:
        with (OUT / f"{name}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header.split())
            writer.writerows(values)
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), layout="constrained", sharex=True)
    x = [r["used"] for r in trace]
    axes[0].plot(x, [r["score"] for r in trace])
    axes[0].set_ylabel("Лучшая оценка F")
    for method in METHODS:
        selected = [r["used"] for r in trace if r["method"] == method]
        axes[1].scatter(selected, [method]*len(selected), s=8)
    axes[1].set_xlabel("Число оценок целевой функции")
    fig.savefig(OUT / "selection.png", dpi=150)
    plt.close(fig)
