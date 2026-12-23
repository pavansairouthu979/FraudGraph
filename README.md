# FraudGraph
## Notebook walkthrough

| Run in order | What to inspect |
| --- | --- |
| [01 · Explore PaySim](notebooks/01_EDA.ipynb) | Fraud frequency, transaction types and correlations |
| [02 · Train models](notebooks/02_Model_Training.ipynb) | Chronological split, destination history and model training |
| [03 · Evaluate predictions](notebooks/03_Model_Evaluation.ipynb) | Precision, recall, false alarms and confusion matrices |

Activate a Python 3.12 virtual environment in the project root, then run

```sh
python -m pip install -r requirements-notebooks.txt
python -m jupyterlab
```

Open the notebooks in order and select **Run All Cells** in each. In VS Code, install the Jupyter extension and select the same environment as the kernel. The first two notebooks reuse data/paysim.csv or invoke the downloader. If Kaggle requires login, follow the manual CSV instructions below.

The default example reads 50,000 simulated payments. Change `limit` in both 01 and 02 for a larger sample. Notebook 03 reads the checkpoint produced by 02. Notebook artifacts go in `data/notebook_run/data/` and stay separate from the dashboard. Use the command-line pipeline below to train the dashboard model.
## Run the dataset pipeline

Use Python 3.12 in the repository root. In Windows Command Prompt use `py -3.12 -m venv .venv` then `.venv\Scripts\activate.bat`. On Linux use `python3.12 -m venv .venv` then `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python download_dataset.py
python preprocess.py
python train.py
python evaluate.py
python -m uvicorn app:app --port 8001
```

Open http://localhost:8001. Stop the server before retraining and restart it to reload the checkpoint. Use only locally generated checkpoints. Keep downloaded data and model files out of Git. Docker builds exclude these local artifacts.
### PaySim mode
The downloader gets the [simulated PaySim benchmark](https://www.kaggle.com/datasets/ealaxi/paysim1) and extracts the full CSV. Allow about 1 GB. If Kaggle asks for login, extract manually as data/paysim.csv. Existing CSV files are reused.

Preprocessing uses the first 50,000 rows by default. Use `python preprocess.py --limit 500000` for a larger run or 0 for all rows on a high-memory machine. Rows must be ordered by step. The step containing the 80% cutoff and all later steps are held out. Each event aggregates up to five previous rows to the same destination including earlier rows within its time step. The models use transaction type, amount and starting balance. Destination links are represented by their feature means. No ending balance or fraud flag is used as input.

Training saves all three models and holdout features to data/pay.joblib. Evaluation writes data/report.json. The dashboard switches automatically to PaySim replay and counterfactual scoring. Overrides keep the original neighborhood. The default example deliberately displays a known fraud case. Class weighting means scores are not calibrated probabilities.

### Original demo without a checkpoint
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
