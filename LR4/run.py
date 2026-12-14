import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path


def generate(config):
    rng = random.Random(config["data_seed"])
    flats = []
    for entrance in range(1, 8):
        areas = [99, 61, 41, 61, 99] if entrance <= 3 else [110, 72, 47, 72, 110]
        for floor in range(2, 13):
            for rooms, area in zip([3, 2, 1, 2, 3], areas):
                flats.append((entrance, floor, rooms, area))
    staff = [83, 150, 300] + [rng.randint(70, 90) for _ in range(7)]
    quotas = [config["budget"] * n / sum(staff) for n in staff]
    limits = [math.ceil(config["owners"] * n / sum(staff)) for n in staff]
    seats = [i for i, limit in enumerate(limits) for _ in range(limit)]
    owners = []
    for inst in rng.sample(seats, config["owners"]):
        entrances = list(range(1, 8))
        if rng.random() < 0.6:
            entrances = sorted(rng.sample(entrances, 3))
        low, high = 2, 12
        if rng.random() < 0.4:
            width = rng.randint(2, 5)
            low = rng.randint(2, 13 - width)
            high = low + width - 1
        rooms = rng.choices([1, 2, 3], [4, 4, 2])[0]
        weight = rng.choices([1, 0.8, 0.9, 0.5], [1, 2, 4, 3])[0]
        owners.append((inst, weight, rooms, low, high, entrances))
    return dict(flats=flats, staff=staff, quotas=quotas, limits=limits, owners=owners)


def solve(data, method, seed):
    rng = random.Random(seed)
    flats, owners = data["flats"], data["owners"]
    remaining = data["quotas"].copy()
    options = []
    for inst, weight, rooms, low, high, entrances in owners:
        choices = [a for a, (e, f, r, _) in enumerate(flats)
                   if e in entrances and low <= f <= high and rooms == r]
        rng.shuffle(choices)
        options.append(choices)
    assigned = {}
    used = set()
    log = []

    def available(i):
        inst = owners[i][0]
        return [a for a in options[i] if a not in used and flats[a][3] <= remaining[inst]]

    def assign(i, a):
        assigned[i] = a
        used.add(a)
        remaining[owners[i][0]] -= flats[a][3]

    if method == "greedy":
        order = sorted(range(len(owners)), key=lambda i: (-owners[i][1], len(options[i])))
        for i in order:
            choices = available(i)
            if choices:
                assign(i, choices[0])
    else:
        round_no = 0
        while True:
            round_no += 1
            bids = {}
            for i, (inst, weight, *_) in enumerate(owners):
                if i in assigned:
                    continue
                choices = available(i)
                if choices:
                    a = choices[0]
                    bid = weight * (1 + 1 / len(choices)) * remaining[inst] / data["quotas"][inst]
                    bids.setdefault(a, []).append((bid, i))
            if not bids:
                break
            for a, offers in bids.items():
                valid = sorted((b, i) for b, i in offers if flats[a][3] <= remaining[owners[i][0]])
                if valid:
                    best, i = valid[-1]
                    price = best if method == "first" else (valid[-2][0] if len(valid) > 1 else 0)
                    assign(i, a)
                    log.append((round_no, a, i, best, price, len(offers)))
    assert len(used) == len(assigned)
    assert all(a in options[i] for i, a in assigned.items())
    assert min(remaining) >= 0
    weight = sum(owners[i][1] for i in assigned)
    return assigned, log, (len(assigned), round(weight, 2), round(sum(remaining), 2),
                           round(weight - 0.001 * sum(remaining), 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/var1.yaml")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.lab > 1:
        from importlib import import_module
        experiment = import_module(f"lab{args.lab}").experiment
        experiment(config, args.seed, solve)
        return
    data = generate(config)
    out = Path("results")
    out.mkdir(exist_ok=True)
    raw = json.dumps(data, separators=(",", ":")).encode()
    (out / "data.json").write_bytes(raw)
    print("SHA-256", hashlib.sha256(raw).hexdigest())
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "method", "assigned", "weight", "unused_m2", "score"])
        for seed in range(args.seed, args.seed + 3):
            for method in ["greedy", "first", "vickrey"]:
                assigned, log, metrics = solve(data, method, seed)
                writer.writerow([seed, method, *metrics])
                (out / f"{seed}-{method}.json").write_text(json.dumps(dict(assigned=assigned, log=log)))
                print(seed, method, *metrics)


if __name__ == "__main__":
    main()
