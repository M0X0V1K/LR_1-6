from lab2 import search, evaluate

data = {
    "flats": [(1, 2, 1, 41), (2, 2, 1, 47), (1, 3, 2, 61), (2, 3, 2, 72)],
    "owners": [(0, 1, 1, 2, 2, [1, 2]), (0, 0.8, 2, 3, 3, [1, 2])],
    "quotas": [120]
}
start = {0: 0, 1: 2}
print("Старт", start, evaluate(data, start))
for name, params in [("Табу", (5, 2, 0, 1)), ("Отжиг", (0, 1, 10, 0.95))]:
    best, curve = search(data, start, 42, *params, steps=100)
    assert best == {0: 1, 1: 3}
    print(name, best, curve[-1])
