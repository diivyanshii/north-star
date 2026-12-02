"""Small JSON API adapter for the existing churn model artifacts."""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import joblib
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PREPROCESSOR = joblib.load(os.path.join(ROOT, "models", "preprocessor.joblib"))
MODEL_FILES = {
    "XGBoost (Proposed)": "xgboost.joblib",
    "Random Forest": "random_forest.joblib",
    "Logistic Regression (Baseline)": "logistic_regression.joblib",
}
MODELS = {}
for name, filename in MODEL_FILES.items():
    try:
        MODELS[name] = joblib.load(os.path.join(ROOT, "models", filename))
    except Exception:
        pass
METRICS_PATH = os.path.join(ROOT, "reports", "evaluation_metrics.json")
with open(METRICS_PATH, encoding="utf-8") as f:
    METRICS = json.load(f) if os.path.exists(METRICS_PATH) else {}


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, status=200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        path = unquote(urlparse(self.path).path)
        if path == "/api/health":
            return self.send_json({"status": "ok"})
        if path == "/api/overview":
            return self.send_json({"metrics": METRICS, "models": list(MODELS)})
        if path.startswith("/reports/figures/"):
            target = os.path.realpath(os.path.join(ROOT, path.lstrip("/")))
            figure_root = os.path.realpath(os.path.join(ROOT, "reports", "figures"))
            if target.startswith(figure_root + os.sep) and os.path.isfile(target):
                data = open(target, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
        self.send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self.send_json({"error": "Not found"}, 404)
        try:
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            model_name = payload.pop("model")
            if model_name not in MODELS:
                return self.send_json({"error": "Choose an available model."}, 400)
            frame = pd.DataFrame({key: [value] for key, value in payload.items()})
            transformed = PREPROCESSOR.transform(frame)
            probability = float(MODELS[model_name].predict_proba(transformed)[0, 1])
            risk_notes, retention_tips = [], []
            if payload["Contract"] == "Month-to-month":
                risk_notes.append("Contract type: month-to-month subscribers present an empirical 42.7% baseline churn rate.")
                retention_tips.append("Propose a discounted 1-year contract with free loyalty credits.")
            if int(payload["tenure"]) < 12:
                risk_notes.append("Tenure under 12 months: early lifecycle customers exhibit significantly higher attrition.")
                retention_tips.append("Schedule a proactive onboarding check-in and service optimization.")
            if payload["InternetService"] == "Fiber optic" and payload["TechSupport"] == "No":
                risk_notes.append("Fiber without tech support: high monthly expenditure without support can drive dissatisfaction.")
                retention_tips.append("Bundle complimentary tech support for 3 months to resolve connectivity issues.")
            if payload["PaymentMethod"] == "Electronic check":
                risk_notes.append("Payment method: electronic check is correlated with elevated churn.")
                retention_tips.append("Incentivize automated autopay via credit card or bank transfer.")
            return self.send_json({"probability": probability, "is_churn": probability >= 0.5,
                                   "risk_level": "high" if probability >= .65 else "moderate" if probability >= .40 else "low",
                                   "risk_notes": risk_notes, "retention_tips": retention_tips})
        except Exception as exc:
            return self.send_json({"error": str(exc)}, 400)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8765), Handler).serve_forever()
