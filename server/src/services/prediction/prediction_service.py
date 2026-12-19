"""Prediction service: patient values in, MetS result out.

Wraps the criteria-based Bayesian network in the PredictionModel repository.
The model decides the status (meets_criteria, does_not_meet_criteria,
higher_risk, lower_risk); the Node server only adds severity on top.
See docs/APP_INTEGRATION.md for the request and response contract.
"""
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request
from flask_cors import CORS


def _model_repo() -> Path:
    if os.getenv("MODEL_REPO"):
        return Path(os.environ["MODEL_REPO"])
    here = Path(__file__).resolve()
    # Local checkout: <repo>/server/src/services/prediction/prediction_service.py
    if len(here.parents) > 4:
        return here.parents[4] / "PredictionModel"
    return here.parent / "PredictionModel"  # Docker: /app/PredictionModel


MODEL_REPO = _model_repo()
sys.path.insert(0, str(MODEL_REPO / "src"))
from mets import config as cfg  # noqa: E402
from mets.model import CriteriaModel  # noqa: E402
from mets.patient import MG_DL_PER_MMOL_L, InvalidPatient, assess_patient  # noqa: E402

app = Flask(__name__)
CORS(app)
model = CriteriaModel.load(cfg.MODEL_PATH)

BASICS = {"age": "age", "gender": "gender", "waistCircumference": "waist",
          "systolicBP": "systolic", "diastolicBP": "diastolic",
          "hypertension": "hypertension", "diabetes": "diabetes", "fattyLiver": "fatty_liver"}
LABS = {"fpg": "glucose", "triglyceride": "triglycerides", "hdlCholesterol": "hdl"}  # in mg/dL
GENDERS = {"Men": "male", "Women": "female"}


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": True})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    basics = {ours: data.get(theirs) for theirs, ours in BASICS.items()}
    basics["gender"] = GENDERS.get(data.get("gender"))
    basics["values_confirmed"] = data.get("valuesConfirmed")
    try:
        labs = {ours: float(data[theirs]) / MG_DL_PER_MMOL_L[ours] for theirs, ours in LABS.items()
                if data.get(theirs) not in (None, "")}
        result = assess_patient(model, {**basics, **labs, "lab_date": data.get("labDate")})
        before_labs = assess_patient(model, basics)
    except InvalidPatient as e:
        return jsonify({"error": "Invalid values", "problems": e.problems}), 400
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid values", "problems": ["Lab results must be numbers."]}), 400
    return jsonify({
        "status": result["status"],
        "hasMetabolicSyndrome": {"meets_criteria": True, "does_not_meet_criteria": False}.get(
            result["status"]),
        "probability": result["probability"],
        "basicProbability": before_labs["probability"],
        "message": result["message"],
        "criteria": result["criteria"],
        "missingTests": result["missing_tests"],
        "mainFactors": result["main_factors"],
        "warnings": result["warnings"],
        "note": result["note"],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5001)))
