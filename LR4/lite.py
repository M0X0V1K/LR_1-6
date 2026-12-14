choices = {"Анна": [1, 2], "Борис": [1], "Вера": [3]}
priority = {"Анна": 3, "Борис": 2, "Вера": 1}


def distribute(auction):
    free = {1, 2, 3}
    result = {}
    while free:
        bids = {}
        for name in sorted(choices, key=priority.get, reverse=True):
            options = [a for a in choices[name] if a in free]
            if name in result or not options:
                continue
            flat = options[0]
            if auction:
                bids.setdefault(flat, []).append((priority[name] / len(options), name))
            else:
                result[name] = flat
                free.remove(flat)
        if not bids:
            break
        for flat, offers in bids.items():
            result[max(offers)[1]] = flat
            free.remove(flat)
    return result


if __name__ == "__main__":
    greedy = distribute(False)
    auction = distribute(True)
    assert greedy == {"Анна": 1, "Вера": 3}
    assert auction == {"Борис": 1, "Вера": 3, "Анна": 2}
    print(greedy, auction, sep="\n")
