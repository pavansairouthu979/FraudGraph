from pathlib import Path

if not Path("data/pay.joblib").exists():
    from synthetic import *
else:
    from pay import restore, report, predict, BaseModel, Field, types, own, DMatrix, np

    models, net, X, y, n = restore()
    metrics = report(models, net, X, y, n)
    name = "FraudGraph"
    info = dict(
        heading="PaySim payment explorer",
        desc=f"Trained on {n:,} simulated payments. Replay {len(X):,} held-out events.",
        task="Replay or change a payment",
        action="Score payment",
        note="Replay ignores the override fields. Changes retain the original destination history.",
        fields=[
            ["row", "Test row (zero based)", str(int(np.flatnonzero(y)[0]))],
            ["mode", "Input", ["Replay", "Override"]],
            ["amount", "Override amount", "900"],
            ["balance", "Override starting balance", "900"],
            ["kind", "Override type", types],
        ],
    )

    class Input(BaseModel):
        row: int = Field(ge=0, lt=len(X))
        mode: str = Field(pattern="^(Replay|Override)$")
        amount: float = Field(ge=0, le=1e12)
        balance: float = Field(ge=0, le=1e12)
        kind: str = Field(pattern="^(" + "|".join(types) + ")$")

    def run(d):
        x = X[[d.row]].copy()
        if d.mode == "Override":
            x[0, :8] = own(d.amount, d.balance, d.kind)
        scores = predict(models, net, x)
        rows = [
            [k, f"{p[0]:.1%} score · holdout AP {metrics[k]['AP']:.3f}", float(p[0])]
            for k, p in scores.items()
        ]
        values = (
            models["XGBoost"]
            .get_booster()
            .predict(DMatrix(x), pred_contribs=True)[0][:-1]
        )
        labels = ["Log amount", "Log balance", "Full balance"] + types
        labels += ["Prior mean " + v for v in labels]
        rows.append(
            [
                "XGBoost SHAP · log odds",
                ", ".join(
                    f"{labels[i]} {values[i]:+.2f}"
                    for i in np.argsort(-abs(values))[:3]
                ),
            ]
        )
        truth = (
            ("Fraud" if y[d.row] else "Legitimate") if d.mode == "Replay" else "Unknown"
        )
        return dict(
            label=f"PaySim #{d.row}",
            title="Review" if scores["GraphSAGE"][0] >= 0.5 else "Below threshold",
            summary=f"{types[x[0, 3:8].argmax()]} · {np.expm1(x[0, 0]):,.2f} · label {truth}",
            rows=rows,
        )
