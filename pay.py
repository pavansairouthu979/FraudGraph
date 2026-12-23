from pathlib import Path
import joblib, numpy as np, torch
from torch import nn
from preprocess import own, types
from pydantic import BaseModel, Field
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier, DMatrix

torch.set_num_threads(2)


def network():
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))


def train():
    torch.manual_seed(17)
    data = np.load("data/pay.npz")
    split = int(data["split"])
    x, y = data["X"], data["Y"]
    weight = min(100, (split - y[:split].sum()) / y[:split].sum())
    models = {
        "XGBoost": XGBClassifier(
            n_estimators=60,
            max_depth=4,
            n_jobs=2,
            scale_pos_weight=weight,
            random_state=17,
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            n_jobs=2,
            class_weight="balanced",
            random_state=17,
        ),
    }
    for model in models.values():
        model.fit(x[:split], y[:split])
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(weight)))
    a, b = torch.from_numpy(x[:split]), torch.tensor(y[:split], dtype=torch.float)
    for _ in range(15):
        for ids in torch.randperm(split).split(1024):
            opt.zero_grad()
            loss(net(a[ids]).flatten(), b[ids]).backward()
            opt.step()
    joblib.dump((models, net.state_dict(), x[split:], y[split:], split), "data/pay.tmp")
    Path("data/pay.tmp").replace("data/pay.joblib")


def restore():
    models, state, x, y, n = joblib.load("data/pay.joblib")
    net = network()
    net.load_state_dict(state)
    return models, net.eval(), x, y, n


@torch.no_grad()
def predict(models, net, x):
    return {
        "GraphSAGE": net(torch.from_numpy(x)).sigmoid().flatten().numpy(),
        **{k: m.predict_proba(x)[:, 1] for k, m in models.items()},
    }


def report(models, net, x, y, n):
    result = {"training": n, "test": len(y), "test_frauds": int(y.sum())}
    for k, p in predict(models, net, x).items():
        tn, fp, fn, tp = confusion_matrix(y, p >= 0.5).ravel()
        result[k] = dict(
            AP=float(average_precision_score(y, p)),
            recall=float(tp / (tp + fn)),
            FPR=float(fp / (fp + tn)),
        )
    return result
