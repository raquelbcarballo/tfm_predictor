from datetime import datetime
import json
from fastapi import FastAPI
import httpx
import joblib
import pandas as pd

app = FastAPI()

model_bin = joblib.load("exports/model.pkl")
model_reg = joblib.load("exports/model_regression.pkl")
model_multi = joblib.load("exports/model_multiclass.pkl")

with open("exports/subject_mapping.json", "r") as f:
    subject_map_bin = json.load(f)
with open("exports/subject_mapping_regression.json", "r") as f:
    subject_map_reg = json.load(f)
with open("exports/subject_mapping_multiclass.json", "r") as f:
    subject_map_multi = json.load(f)


def predict_student_all(data: dict):
    df = pd.DataFrame([data])

    df["last_connection"] = pd.to_datetime(df["last_connection"])
    if df["last_connection"].dt.tz is not None:
        df["last_connection"] = df["last_connection"].dt.tz_localize(None)

    df["days_since_last_connection"] = (
        datetime.today() - df["last_connection"]
    ).dt.days

    if pd.isna(df["days_since_last_connection"].iloc[0]):
        df["days_since_last_connection"] = 9999

    subject_name = df["subject"].iloc[0]
    df["subject_encoded"] = subject_map_bin.get(subject_name, 0.5)

    features_bin = [
        "aiquiz_%_difficulty",
        "aiquiz_%_successes",
        "autocorector_assignments_count",
        "autocorector_median_score",
        "autocorector_min_last_submitted_score",
        "autocorector_total_attempts",
        "autocorector_median_attempts",
        "days_since_last_connection",
        "subject_encoded",
    ]

    pred_bin = model_bin.predict(df[features_bin])
    passed = int(pred_bin[0])
    status = "aprobado" if passed == 1 else "suspenso"

    features_general = [
        "autocorector_assignments_count",
        "aiquiz_%_successes",
        "autocorector_min_last_submitted_score",
        "autocorector_median_score",
        "aiquiz_%_difficulty",
        "autocorector_median_attempts",
    ]

    pred_note = float(model_reg.predict(df[features_general])[0])
    pred_group_idx = int(model_multi.predict(df[features_general])[0])

    return {
        "predicted_status": status,
        "predicted_note": round(pred_note, 2),
        "predicted_group": pred_group_idx,
    }


@app.post("/predict")
async def predict(data: dict):
    resultado = predict_student_all(data)
    return resultado


@app.post("/save_predictions")
async def disparar_predicciones():
    try:
        print("FastAPI: Recibida orden. Pidiendo métricas a Next.js...")

        nextjs_get_url = "http://localhost:3002/api/predictor/metrics"

        async with httpx.AsyncClient(timeout=60.0) as client:
            response_get = await client.get(nextjs_get_url)

            if response_get.status_code != 200:
                return {
                    "error": f"No se pudieron obtener los alumnos de Next.js: {response_get.text}"
                }

            alumnos_db = response_get.json()

        if not alumnos_db:
            return {"message": "No hay alumnos para procesar"}

        resultados_para_nextjs = []
        for alumno in alumnos_db:
            prediccion = predict_student_all(alumno)
            resultados_para_nextjs.append(
                {
                    "student_id": alumno["student_id"],
                    "predicted_status": prediccion["predicted_status"],
                    "predicted_note": prediccion["predicted_note"],
                    "predicted_group": prediccion["predicted_group"],
                }
            )

        nextjs_post_url = "http://localhost:3002/api/predictor/sync"

        async with httpx.AsyncClient(timeout=60.0) as client:
            response_post = await client.post(
                nextjs_post_url, json=resultados_para_nextjs
            )

        if response_post.status_code == 200:
            print("Predicciones sincronizadas correctamente")
            return {
                "success": True,
                "message": "Predicciones sincronizadas correctamente",
            }
        else:
            return {
                "error": f"Error al guardar predicciones en Next.js: {response_post.text}"
            }

    except Exception as e:
        print(f"Error crítico en FastAPI: {e}")
        return {"error": str(e)}
