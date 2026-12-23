from fastapi.testclient import TestClient
from app import app, engine


def test_flow():
    client = TestClient(app)
    assert client.get("/").status_code == 200
    state = client.get("/api/state").json()
    data = {k: (v[0] if isinstance(v, list) else v) for k, l, v in state["fields"]}
    assert client.post("/api/run", json={}).status_code == 422
    result = client.post("/api/run", json=data).json()
    assert result["rows"] and result["title"]
    assert client.get("/api/state").json()["history"][0] == result
    assert TestClient(app).get("/api/state").json()["history"] == []
    print(result)


def test_risk():
    if hasattr(engine, "models"):
        assert engine.metrics["test"] == len(engine.X)
        assert engine.metrics["test_frauds"] > 0
        return
    assert len(engine.metrics) == 3
    assert engine.X[0, 3:].sum() == 0
    for score in engine.predict(engine.X[-30:]).values():
        assert ((score >= 0) & (score <= 1)).all()
