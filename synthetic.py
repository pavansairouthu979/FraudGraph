import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, confusion_matrix
from xgboost import XGBClassifier, DMatrix
from pydantic import BaseModel, Field

name = "FraudGraph"
info = dict(
    heading="Transaction risk explorer",
    desc="Compare three risk models and inspect activity on a shared device.",
    task="Score a payment",
    action="Score transaction",
    note="Synthetic payments only. Scores are uncalibrated. Review threshold 0.50.",
    fields=[
        ["amount", "Amount (USD)", "890"],
        ["device", "Device ID (0–299)", "4"],
        ["age", "Account age in days", "2"],
        ["hour", "Hour (0–23)", "3"],
    ],
)


class Input(BaseModel):
    amount: float = Field(gt=0, le=100000)
    device: int = Field(ge=0, lt=300)
    age: int = Field(ge=0, le=36500)
    hour: int = Field(ge=0, le=23)


torch.manual_seed(17)
torch.set_num_threads(1)
rng = np.random.default_rng(17)
history = [[] for _ in range(300)]


def features(d):
    own = np.array([np.log1p(d.amount) - 5, float(d.age < 15), float(d.hour < 6)])
    past = history[d.device][-5:]
    mean = np.mean([x for _, x in past], axis=0) if past else np.zeros(3)
    return np.r_[own, mean]


X, Y = [], []
for i in range(6000):
    device = int(rng.integers(300))
    ring = device < 35
    d = Input(
        amount=min(99999, rng.lognormal(4.5 + ring, 1)),
        device=device,
        age=int(rng.exponential(15 if ring else 150)),
        hour=int(rng.integers(24)),
    )
    x = features(d)
    X.append(x)
    Y.append(
        int(rng.random() < 1 / (1 + np.exp(5 - 2.8 * ring - x[:3] @ [0.85, 1.15, 0.7])))
    )
    history[device].append((i, x[:3]))
X = np.float32(X)
Y = np.array(Y)
split = 4800
# One mean-GraphSAGE layer on directed transaction edges, followed by a binary head.
net = nn.Sequential(nn.Linear(6, 24), nn.ReLU(), nn.Linear(24, 1))
opt = torch.optim.Adam(net.parameters(), lr=0.035)
loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(6.0))
for _ in range(110):
    opt.zero_grad()
    loss(
        net(torch.tensor(X[:split])).flatten(), torch.tensor(Y[:split]).float()
    ).backward()
    opt.step()
trees = {
    "XGBoost": XGBClassifier(
        n_estimators=65, max_depth=3, n_jobs=1, scale_pos_weight=6, random_state=17
    ),
    "Random forest": RandomForestClassifier(
        n_estimators=90, max_depth=8, class_weight={0: 1, 1: 6}, random_state=17
    ),
}
for model in trees.values():
    model.fit(X[:split], Y[:split])


@torch.no_grad()
def predict(x):
    return {
        "GraphSAGE": net(torch.tensor(x)).sigmoid().flatten().numpy(),
        **{k: m.predict_proba(x)[:, 1] for k, m in trees.items()},
    }


metrics = {}
for k, p in predict(X[split:]).items():
    tn, fp, fn, tp = confusion_matrix(Y[split:], p >= 0.5).ravel()
    metrics[k] = (
        f"AP {average_precision_score(Y[split:], p):.3f} · recall {tp / (tp + fn):.1%} · false positives {fp / (fp + tn):.1%}"
    )


def run(d):
    x = np.float32([features(d)])
    scores = predict(x)
    rows = [
        [k, f"{p[0]:.1%} score · test {metrics[k]}", float(p[0])]
        for k, p in scores.items()
    ]
    contrib = (
        trees["XGBoost"].get_booster().predict(DMatrix(x), pred_contribs=True)[0][:-1]
    )
    labels = [
        "Log amount",
        "New account",
        "Night payment",
        "Prior log amount",
        "Prior new accounts",
        "Prior night payments",
    ]
    rows.append(
        [
            "XGBoost · largest SHAP contributions (log odds)",
            "  /  ".join(
                f"{labels[i]} {contrib[i]:+.2f}" for i in np.argsort(-abs(contrib))[:3]
            ),
        ]
    )
    graph = [f"Device {d.device}"] + [
        f"TX {i} · ${np.expm1(v[0] + 5):.0f}" for i, v in history[d.device][-5:]
    ]
    return dict(
        label=f"${d.amount:,.2f} · device {d.device}",
        title="Review" if scores["GraphSAGE"][0] >= 0.5 else "Below threshold",
        summary="GraphSAGE decision · latest linked transactions below. Test set contains 1,200 later payments.",
        graph=graph,
        rows=rows,
    )
