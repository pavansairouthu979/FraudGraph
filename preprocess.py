import csv, argparse, math
from itertools import islice
import numpy as np

types = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]


def own(amount, balance, kind):
    return [
        math.log1p(amount),
        math.log1p(balance),
        float(abs(amount - balance) < 0.01),
        *[float(kind == k) for k in types],
    ]


def prepare(rows):
    history = {}
    X = []
    Y = []
    steps = []
    for row in rows:
        step = int(row["step"])
        if steps and step < steps[-1]:
            raise ValueError("Sort CSV by step")
        dest = row["nameDest"]
        x = own(float(row["amount"]), float(row["oldbalanceOrg"]), row["type"])
        links = history.setdefault(dest, [])
        mean = np.mean(links, axis=0).tolist() if links else [0.0] * len(x)
        X.append(x + mean)
        links.append(x)
        if len(links) > 5:
            links.pop(0)
        steps.append(step)
        Y.append(int(row["isFraud"]))
    if len(steps) < 2:
        raise ValueError("Need more rows")
    split = int(np.searchsorted(steps, steps[int(0.8 * len(steps))]))
    if len(set(Y[:split])) < 2 or len(set(Y[split:])) < 2:
        raise ValueError("Increase --limit for both classes in each time partition")
    return np.array(X, dtype="f"), np.array(Y), split


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50000)
    n = parser.parse_args().limit
    with open("data/paysim.csv", encoding="utf-8-sig", newline="") as f:
        x, y, split = prepare(islice(csv.DictReader(f), n or None))
    np.savez("data/pay.npz", X=x, Y=y, split=split)
    print(len(y), "rows", split, "training", sum(y), "fraud")
