from lite3 import data, start
from lab6 import session, METHODS

best, log = session(data, start, 42, "ucb", blocks=10)
assert {event["method"] for event in log} == set(METHODS)
assert best == {0: 1, 1: 3}
for event in log:
    print(event["used"], event["method"], event["score"])
