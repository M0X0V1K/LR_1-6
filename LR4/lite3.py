from lab3 import genetic

data = {
    "flats": [(1, 2, 1, 41), (2, 2, 1, 47), (1, 3, 2, 61), (2, 3, 2, 72)],
    "owners": [(0, 1, 1, 2, 2, [1, 2]), (0, 0.8, 2, 3, 3, [1, 2])],
    "quotas": [120]
}
start = {0: 0, 1: 2}

if __name__ == "__main__":
    best, history = genetic(data, start, 42, size=10, mutation=0.3, steps=20)
    assert best == {0: 1, 1: 3}
    print(start, history[0, 0], "->", best, history[-1, 0])
