import numpy as np
from lab4 import Swarm, objective, METHODS

for name in ("Sphere", "Rastrigin", "Rosenbrock"):
    point = np.ones((1, 10)) if name == "Rosenbrock" else np.zeros((1, 10))
    assert objective(name, point)[0] == 0

for method in METHODS:
    x, score, curve = Swarm(method, 42, 2).minimize(lambda x: objective("Sphere", x), -5.12, 5.12, 100)
    assert score <= curve[0][1]
    print(method, curve[0][1], "->", score)
