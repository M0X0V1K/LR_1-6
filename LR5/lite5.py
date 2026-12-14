import random
from lite3 import data, start
from lab2 import evaluate
from lab5 import descend, neighbors, METHODS

for name in METHODS:
    best, changes = descend(data, neighbors(data), start, name, random.Random(42))
    assert best == {0: 1, 1: 3}
    print(name, changes, evaluate(data, best))
