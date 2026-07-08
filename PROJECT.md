# MLOps Pipeline with Drift Detection — Execution Plan

End-to-end churn prediction system: train → track → serve → monitor → detect drift → retrain.
Target audience: Austin MLE/DS hiring managers who want proof you can operate a model, not just fit one.

---

## 0. Prerequisites

- Python 3.11, Docker Desktop, an AWS account (free tier is fine), a Kaggle account.
- `git`, `docker compose` (v2 syntax), `make` (optional, for convenience commands).
- Rough time budget: 15-25 hours spread over 1-2 weeks if you work evenings.

---

## 1. Repo skeleton

Create this structure first — it's the backbone everything else plugs into.

```
MLOps-Pipeline-with-Drift-Detection/
├── data/
│   ├── raw/                  # original Kaggle CSV, gitignored
│   └── processed/            # train/test splits, gitignored
├── src/
│   ├── features.py           # feature engineering (shared by train + serve)
│   ├── train.py               # training + MLflow logging + registration
│   └── config.py              # thresholds, paths, MLflow URI, S3 bucket, etc.
├── serving/
│   └── app.py                 # FastAPI app
├── monitoring/
│   ├── generate_report.py     # Evidently drift report generator
│   └── check_drift.py         # PSI/KS check → alert trigger
├── dags/
│   └── retrain_dag.py         # Airflow DAG (or a simple cron script if skipping Airflow)
├── docker/
│   ├── Dockerfile.train
│   ├── Dockerfile.serve
│   └── Dockerfile.mlflow
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Init git and commit this skeleton before writing any logic — you want a clean history showing incremental progress (good for the "walk me through your repo" interview moment).

```bash
git init
git add -A && git commit -m "scaffold repo structure"
```

---

## 2. Get the data

1. Download the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 rows, 20 features) from Kaggle.
2. Drop it at `data/raw/telco_churn.csv`.
3. Add `data/` to `.gitignore` (don't commit raw data — mention in README how to fetch it, e.g. via `kaggle datasets download`).

Do a quick EDA in a throwaway notebook (`notebooks/eda.ipynb`, also gitignored or kept minimal) to confirm:
- Class balance (~27% churn — imbalanced, worth noting in interviews).
- `TotalCharges` has some blank strings that need numeric coercion.
- Which categorical columns need encoding.

This EDA doesn't need to ship in the repo — just enough to write `src/features.py` correctly.

---

## 3. Feature engineering (`src/features.py`)

Write **one** shared feature pipeline used by both training and serving — this is the detail that signals production maturity (train/serve skew is the #1 real-world MLOps bug).

- Load raw CSV → coerce `TotalCharges` to numeric, fill/drop nulls.
- Encode categoricals (OneHotEncoder or ordinal, your call — document the choice).
- Build a `sklearn.Pipeline` or a plain function that takes a raw row/DataFrame and returns model-ready features.
- Export the fitted preprocessor as an MLflow artifact alongside the model (critical: whatever encodes categoricals at train time must be reused at inference time, not reimplemented in FastAPI).

Return: `X_train, X_test, y_train, y_test, preprocessor`.

---

## 4. MLflow tracking server

You have two options — pick based on how much AWS setup you want to do early:

**Local-first (recommended to start):** run MLflow with local file store, add S3 backend later once the rest works.

**Full setup (matches project spec):**
- MLflow tracking server backed by a Postgres (or SQLite for simplicity) metadata store.
- Artifact store → S3 bucket (`s3://<your-bucket>/mlflow-artifacts`).
- Create the bucket: `aws s3 mb s3://<your-name>-mlflow-artifacts`.
- Set IAM credentials the MLflow container can use (an IAM user with `s3:PutObject/GetObject/ListBucket` scoped to that bucket — don't use root credentials).

`docker-compose.yml` service for MLflow:

```yaml
mlflow:
  build: ./docker/Dockerfile.mlflow
  ports: ["5000:5000"]
  environment:
    - AWS_ACCESS_KEY_ID=${AWS_ACCESS_KEY_ID}
    - AWS_SECRET_ACCESS_KEY=${AWS_SECRET_ACCESS_KEY}
  command: >
    mlflow server
    --backend-store-uri sqlite:///mlflow.db
    --default-artifact-root s3://<your-bucket>/mlflow-artifacts
    --host 0.0.0.0 --port 5000
```

Verify: `docker compose up mlflow`, open `http://localhost:5000`.

---

## 5. Training pipeline (`src/train.py`)

```python
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("churn-prediction")

for model_name, model, params in candidates:
    with mlflow.start_run(run_name=model_name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        mlflow.log_params(params)
        mlflow.log_metrics({
            "accuracy": accuracy_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, proba),
            "f1": f1_score(y_test, preds),
        })
        mlflow.sklearn.log_model(model, "model", registered_model_name="churn-classifier")
```

Run at least **5 experiments** so your MLflow UI screenshot has something to compare:
1. XGBoost, default params
2. XGBoost, tuned (grid/random search or Optuna — bonus points for Optuna)
3. LightGBM
4. Logistic Regression (baseline — always include a dumb baseline, interviewers like seeing you reason about lift over baseline)
5. A PyTorch/sklearn MLP (the "second comparison" from the spec — lets you answer "why XGBoost over neural net?" with actual numbers instead of a hand-wave)

After picking a winner in the MLflow UI, promote it:
```python
client = mlflow.MlflowClient()
client.transition_model_version_stage(
    name="churn-classifier", version=<winning_version>, stage="Production"
)
```

Log a SHAP summary plot as an MLflow artifact for the winning run — gives you the "product team needs SHAP explanations" interview talking point with real evidence.

---

## 6. Serving (`serving/app.py`, FastAPI)

```python
from fastapi import FastAPI
import mlflow

app = FastAPI()
model = mlflow.pyfunc.load_model("models:/churn-classifier/Production")

@app.post("/predict")
def predict(payload: CustomerFeatures):
    df = to_dataframe(payload)          # reuse src/features.py preprocessing
    proba = model.predict(df)[0]
    return {"churn_probability": float(proba), "confidence": abs(proba - 0.5) * 2}
```

- Load the model **once at startup**, not per-request.
- Log every inference (features + prediction + timestamp) to a file or lightweight table (`data/inference_log.csv` or SQLite) — this becomes the "current" dataset Evidently compares against training data. Without this log, there's nothing to monitor.
- Add a `/health` endpoint for the Docker healthcheck.

---

## 7. Simulate production drift

Interviewers will ask "how did you test the drift detection actually works?" — have an answer ready. Write a small script (`src/simulate_traffic.py`) that:
1. Sends the FastAPI endpoint a batch of realistic requests sampled from the test set (no drift — sanity check).
2. Sends a second batch where you deliberately perturb a feature distribution (e.g., shift `tenure` down, bump `MonthlyCharges` up — mimicking "a product update changed user behavior").

This gives you the "detected drift in week 3" narrative for real, not just as a hypothetical.

---

## 8. Monitoring with Evidently (`monitoring/generate_report.py`)

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset

report = Report(metrics=[DataDriftPreset(), TargetDriftPreset()])
report.run(reference_data=train_df, current_data=inference_log_df)
report.save_html("monitoring/reports/drift_report.html")
```

`monitoring/check_drift.py`:
- Pull PSI per feature from the Evidently report's JSON output (`report.as_dict()`).
- If any feature's PSI > 0.2 → trigger alert.
- KS test on the prediction distribution (train-time predicted probabilities vs. current) for output drift, separate from input drift.

Alerting — keep it simple and free:
- Slack incoming webhook (`requests.post(webhook_url, json={"text": "..."})`) — free, 10 minutes to set up, looks legitimate in a screenshot.
- Or just email via SMTP if you don't want a Slack workspace.

Schedule this weekly. Two options:
- **Airflow** (matches the original spec, heavier to run) — a DAG with tasks: `run_inference_batch → generate_report → check_drift → conditionally trigger retrain_dag`.
- **Simple cron / APScheduler** inside a container — much less setup, same story in an interview ("I used a lightweight scheduler; the design generalizes to Airflow in a team setting"). Recommended if you're time-boxed.

---

## 9. Retraining loop — champion/challenger

When drift check fails:
1. Kick off `src/train.py` again on updated data (or just the same data if you're simulating — note this honestly in the README).
2. Register the new run as a new model version, but do **not** auto-promote.
3. Evaluate challenger vs. current Production model on a held-out labeled set.
4. Promote only if the challenger wins (e.g., higher ROC-AUC by some margin) — this is your answer to "how do you handle retraining?"

Implement as a script `src/promote_challenger.py` callable from the DAG/cron job.

---

## 10. Docker Compose — tie it together

Services: `mlflow`, `train` (one-shot, run on demand), `serve` (FastAPI), `monitor` (scheduler container running the weekly check).

```bash
docker compose up -d mlflow
docker compose run train           # populates MLflow with experiments
docker compose up -d serve monitor
```

README's "How to run" section should be exactly this — 3-4 commands, works from a clean clone (except needing AWS creds in `.env`).

---

## 11. Deploy to AWS EC2 (do this last, once local Docker Compose works end-to-end)

1. Launch a small EC2 instance (t3.medium is plenty; t2.micro if you want to stay in free tier but expect it to be slow).
2. Install Docker + Docker Compose on the instance.
3. Copy the repo (`git clone` on the instance) and `.env` (never commit secrets — copy via `scp` or a secrets manager).
4. `docker compose up -d` on the instance.
5. Open the security group for port 8000 (FastAPI) and optionally 5000 (MLflow UI) to your IP only, not `0.0.0.0/0`.
6. Take your screenshots here: MLflow UI, a `curl` against the live `/predict` endpoint, the Evidently HTML report opened in a browser.

Note in the README that this is a demo deployment (single EC2 instance, no autoscaling/load balancer) — don't overclaim production-grade infra you didn't build.

---

## 12. Polish for portfolio/interview

- **Architecture diagram**: Train → MLflow (tracking + registry, S3 artifacts) → FastAPI (serving) → Evidently (monitoring) → Alert → Retrain loop back to Train. Draw with [Excalidraw](https://excalidraw.com) or Figma, export as PNG into `docs/architecture.png`, embed in README.
- **README structure**: Problem statement → Architecture diagram → Tech stack table → How to run → Screenshots (MLflow comparison, Evidently report) → Results (model comparison table with metrics) → What I'd do differently at scale (shows self-awareness: real Airflow, feature store, canary deploys, etc.)
- **Screenshots to capture**:
  1. MLflow experiment comparison view, 5+ runs, columns sorted by ROC-AUC.
  2. Evidently drift report — the summary dashboard view with red/green feature drift table.
  3. FastAPI `/docs` Swagger UI showing the `/predict` schema.
- Push to GitHub with a real commit history (not one giant commit) — commit after each numbered section above.

---

## 13. Interview answers to have ready (from the original brief)

- **"What metrics did you monitor?"** → PSI per input feature (threshold 0.2), KS test on the prediction distribution, weekly accuracy against a labeled holdout.
- **"How do you handle retraining?"** → Champion/challenger: new model trained on drifted data but only promoted after beating the current Production model on an A/B holdout evaluation — prevents auto-promoting a worse model just because drift was detected.
- **"Why XGBoost over a neural net?"** → Tabular data with ~20 features and 7K rows; tree ensembles reliably outperform MLPs at this scale (cite your actual measured delta from step 5); also need SHAP explanations for the product team to act on churn drivers — much cheaper to get faithful SHAP values from a tree model.
- **"What would break at 10x the scale?"** → SQLite backend store, single EC2 instance, no autoscaling, no feature store, batch (not streaming) drift checks. Name these honestly; it shows maturity.

---

## Suggested execution order (checklist)

- [ ] Repo skeleton + git init
- [ ] Kaggle data downloaded, EDA done
- [ ] `src/features.py` shared preprocessing
- [ ] MLflow server running (local, then S3-backed)
- [ ] `src/train.py` — 5+ logged runs, best model registered to Production
- [ ] SHAP artifact logged for winning run
- [ ] FastAPI `/predict` serving from registry, inference logging in place
- [ ] `simulate_traffic.py` — normal batch + drifted batch
- [ ] Evidently report generation + PSI/KS check script
- [ ] Slack/email alert wired up
- [ ] Champion/challenger retrain script
- [ ] Docker Compose brings up the full stack from a clean clone
- [ ] Deployed to EC2, screenshots captured
- [ ] Architecture diagram drawn
- [ ] README finished, repo pushed to GitHub
- [ ] Interview answers rehearsed out loud once
