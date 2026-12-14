import csv
import numpy as np
from lab2 import evaluate, subset
from lab3 import options


def tune(config, seed, swarm, out):
    data = subset(config)
    choices = options(data)
    owners = data["owners"]
    areas = [f[3] for f in data["flats"]]
    groups = [p[0] for p in owners]
    demand = [0]*len(areas)
    for row in choices:
        for a in row:
            demand[a] += 1
    cache = {}

    def greedy(theta):
        penalty, risk, status = theta
        order = sorted(range(len(owners)), key=lambda i: -(status*owners[i][1] + risk/(1+len(choices[i]))))
        remaining = data["quotas"].copy()
        used = set()
        result = {}
        for i in order:
            group = groups[i]
            candidates = [a for a in choices[i] if a not in used and areas[a] <= remaining[group]]
            if candidates:
                a = min(candidates, key=lambda a: penalty*(remaining[group]-areas[a])/100 + risk*demand[a]/100)
                used.add(a)
                result[i] = a
                remaining[group] -= areas[a]
        return result

    def loss(points):
        values = []
        for point in points:
            key = tuple(np.round(point, 5))
            if key not in cache:
                cache[key] = evaluate(data, greedy(key))
            values.append(-cache[key])
        return np.array(values)

    with (out / "housing.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "lambda", "mu", "status", "initial", "best", "assigned"])
        for number in range(seed, seed+10):
            x, score, _ = swarm("PSO", number, 3).minimize(loss, 0.01, 3.0, 30)
            best = greedy(np.round(x, 5))
            assert evaluate(data, best) == -score
            writer.writerow([number, *np.round(x, 5), evaluate(data, greedy((1, 1, 1))), -score, len(best)])
