# Model-as-a-Service with a Drift Monitor — Square 1 AI starter

**Part of [Square 1 AI](https://square1-tutor.vercel.app) · Advanced Data Science · Project 3.**

✅ **Data included.** The dataset is committed in [`dataset/`](dataset/) — the same standardized, 100% synthetic, Square 1-owned dataset every learner uses (no third-party or personal data). You can also download it as a single zip from the project page on Square 1.

🚀 **Start here.** Implement the function stubs (they `raise NotImplementedError`) until the contract tests pass, then build out the full solution described in the project brief. Nova reviews your code + git history.

MIT licensed — fork it, build on it, put it in your portfolio.

---

# Model-as-a-Service with a Drift Monitor — starter

Starter for Square 1 AI **Advanced Data Science · Project 3**. Wrap a churn model as a FastAPI service and watch its inputs for drift.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data
Download `train.csv` and `shifted_batch.csv` from your project page (Resources → Dataset) into `data/`.

## Your task
Three tests define the contract — they fail until you implement the stubs in `service/`:
```bash
pytest -q
python -m service.train          # train + save model.joblib and reference profile
python run.py                    # start the FastAPI service (uvicorn)
```
Pipeline: `train_model` (leak-free sklearn `Pipeline` + saved **reference profile**, fixed seed) → FastAPI `POST /predict` (Pydantic-validated; bad input → `422`, not `500`) → `drift.detect_drift` (PSI for categorical/binned, KS for continuous; per-feature score + overall `drifted` verdict). Then run the **clean vs shifted** batch demo — the clean batch must NOT flag, the shifted one MUST — and put the before/after numbers in your README plus a `RUNBOOK.md`.

Keep training / serving / drift in separate modules. Full brief, rubric, and references are on your Square 1 project page. MIT licensed.
