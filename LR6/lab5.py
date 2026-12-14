import csv
import json
import random
from pathlib import Path
from statistics import mean
from time import perf_counter

from lab2 import evaluate, search, subset
from lab3 import genetic, options

OUT = Path("results/lab5")
METHODS = ["best", "random", "first"]


def neighbors(data):
    legal = options(data)
    result = {}
    for i, row in enumerate(legal):
        for a in row:
            result[i, a] = [b for b in row if abs(a-b) in (1, 5, 55)
                            and (abs(a-b) == 55 or a//55 == b//55)]
    return result


def descend(data, graph, start, method, rng):
    current = start.copy()
    changes = 0
    while True:
        used = set(current.values())
        moves = [(i, b) for i, a in current.items() for b in graph[i, a] if b not in used]
        if method == "random":
            rng.shuffle(moves)
            moves = moves[:10]
        best_gain = 0
        for i, b in moves:
            gain = data["flats"][b][3] - data["flats"][current[i]][3]
            if gain <= best_gain:
                continue
            group = data["owners"][i][0]
            spent = sum(data["flats"][a][3] for j, a in current.items() if data["owners"][j][0] == group)
            if spent + gain <= data["quotas"][group]:
                best_gain = gain
                best_move = i, b
                if method != "best":
                    break
        if not best_gain:
            return current, changes
        i, b = best_move
        current[i] = b
        changes += 1


def experiment(config, seed, solve):
    data = subset(config)
    graph = neighbors(data)
    OUT.mkdir(exist_ok=True, parents=True)
    rows, solutions = [], {}
    for source in ["tabu", "ga"]:
        previous = "lab2" if source == "tabu" else "lab3"
        saved = json.loads(Path(f"results/{previous}/solutions.json").read_text())
        record = max(({int(i): a for i, a in x.items()} for x in saved.values()),
                     key=lambda x: evaluate(data, x))
        for number in range(seed, seed+10):
            start = solve(data, "greedy", number)[0]
            modes = [("none", "none")] + [(m, t) for m in METHODS for t in ("end", "periodic")]
            for method, mode in modes:
                elapsed, count = 0, 0
                rng = random.Random(number)

                def refine(x):
                    nonlocal elapsed, count
                    begin = perf_counter()
                    y, steps = descend(data, graph, x, method, rng)
                    elapsed += perf_counter()-begin
                    count += steps
                    return y

                begin = perf_counter()
                callback = refine if mode == "periodic" else None
                if source == "tabu":
                    best = search(data, start, number, 5, 10, 0, 1, refine=callback)[0]
                else:
                    best = genetic(data, start, number, mutation=0.01, refine=callback)[0]
                if mode == "end":
                    best = refine(best)
                total = perf_counter()-begin
                score = evaluate(data, best)
                if mode == "none":
                    base = score
                rows.append([source, number, method, mode, base, score, count, elapsed, total, int(score < base)])
                solutions[f"{source}-{number}-{method}-{mode}"] = best
        for method in METHODS:
            y, changes = descend(data, graph, record, method, random.Random(seed))
            solutions[f"record-{source}-{method}"] = y
            print(source, method, evaluate(data, record), evaluate(data, y), changes)
    (OUT / "solutions.json").write_text(json.dumps(solutions))
    with (OUT / "runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("source seed method mode base score changes local_s total_s worse".split())
        writer.writerows(rows)
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("source method mode mean best changes local_s total_s worse_rate".split())
        for source in ("tabu", "ga"):
            for method, mode in modes:
                group = [r for r in rows if (r[0],r[2],r[3]) == (source, method, mode)]
                writer.writerow([source, method, mode, mean(r[5] for r in group), max(r[5] for r in group),
                                 *[mean(r[i] for r in group) for i in range(6, 10)]])
