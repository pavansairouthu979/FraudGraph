# FraudGraph
Explore a payment's device neighborhood, compare three models and inspect XGBoost TreeSHAP contributions.

Synthetic generator → directed device-sharing graph → mean aggregation → PyTorch GraphSAGE / XGBoost / random forest → FastAPI dashboard.

Startup regenerates 6,000 seeded payments with higher hidden risk on 35 devices. Each transaction links to up to five earlier transactions sharing a device. The single GraphSAGE layer concatenates own features and neighbor means before a learned projection. Both tree baselines use the same six inputs. The first 4,800 payments train the models. The final 1,200 measure average precision (AP), recall and false positive rate at a fixed 0.5 threshold. Positive weighting makes scores unsuitable as probabilities. Incoming queries simulate new events without changing the reference graph. No real payment data or external validation.

## Local setup
Use Linux x86-64 and Python 3.12. Run from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app:app --port 8000
```

Open http://localhost:8000 and submit the prefilled example. Open /docs for interactive API requests. GET /api/state returns field choices and recent runs. POST /api/run accepts JSON. Only requests with a session cookie persist results.

Alternatively build with `docker build -t local-lab .` and run with `docker run --rm -p 127.0.0.1:8000:8000 local-lab`. Container history disappears on removal.

## Scope
Single-machine portfolio prototype. Browser sessions separate recent results using random cookies. SQLite retains results locally in history.db until removed. Use synthetic data only. No identity management, access controls for public hosting, billing or production monitoring. Keep bound to localhost.

Seed 17 reference run on CPU, average precision by model
- GraphSAGE 0.484
- XGBoost 0.474
- Random forest 0.470

### Browser verification
With the API running, install Playwright in the same environment and run the browser smoke test.
```sh
python -m pip install playwright
python -m playwright install chromium
python browser_smoke.py 8000
```
The check submits the example, reloads the session and checks for horizontal overflow at 390px.
