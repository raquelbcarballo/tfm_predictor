import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from loaders.autocorector_loader import (
    clean_autocorector_data,
    load_autocorector_data,
)
from loaders.aiquiz_loader import clean_aiquiz_data, load_aiquiz_data
from loaders.moodle_loader import clean_moodle_data, load_moodle_data
from loaders.notes_loader import clean_notes_data, load_notes_data
from sklearn.model_selection import GridSearchCV, train_test_split
from xgboost import XGBClassifier, XGBRegressor


def obtain_data():
    df_aiquiz = load_aiquiz_data("exports/raw/aiquiz/questions.json")
    df_aiquiz = clean_aiquiz_data(df_aiquiz)
    df_aiquiz.to_csv("exports/cleaned/df_aiquiz.csv", index=False)

    df_autocorector = load_autocorector_data(
        "exports/raw/autocorector/autocorector.csv"
    )
    df_autocorector = clean_autocorector_data(df_autocorector)
    df_autocorector.to_csv("exports/cleaned/df_autocorector.csv", index=False)

    (
        df_users,
        df_logs_bbdd_gib,
        df_logs_bdfi_gisd,
        df_logs_bbdd,
        df_logs_bdfi,
        df_logs_bdnr,
        df_logs_cdps,
        df_logs_core,
        df_logs_fbid,
        df_logs_ibdn,
        df_logs_iweb,
        df_logs_sibd,
    ) = load_moodle_data(
        users="exports/raw/moodle/moodle_users.csv",
        logs_bbdd_gib="exports/raw/moodle/logs/logs_bbdd_gib.xlsx",
        logs_bdfi_gisd="exports/raw/moodle/logs/logs_bbdd_gisd.xlsx",
        logs_bbdd="exports/raw/moodle/logs/logs_bbdd.csv",
        logs_bdfi="exports/raw/moodle/logs/logs_bdfi.xlsx",
        logs_bdnr="exports/raw/moodle/logs/logs_bdnr.xlsx",
        logs_cdps="exports/raw/moodle/logs/logs_cdps.xlsx",
        logs_core="exports/raw/moodle/logs/logs_core.xlsx",
        logs_fbid="exports/raw/moodle/logs/logs_fbid.xlsx",
        logs_ibdn="exports/raw/moodle/logs/logs_ibdn.xlsx",
        logs_iweb="exports/raw/moodle/logs/logs_iweb.csv",
        logs_sibd="exports/raw/moodle/logs/logs_sibd.xlsx",
    )
    df_last_connection = clean_moodle_data(
        df_users,
        df_logs_bbdd_gib,
        df_logs_bdfi_gisd,
        df_logs_bbdd,
        df_logs_bdfi,
        df_logs_bdnr,
        df_logs_cdps,
        df_logs_core,
        df_logs_fbid,
        df_logs_ibdn,
        df_logs_iweb,
        df_logs_sibd,
    )
    df_last_connection.to_csv("exports/cleaned/df_last_connection.csv", index=False)

    (
        df_bbdd,
        df_bdfi,
        df_iweb,
        df_sibd,
    ) = load_notes_data(
        bbdd_notes="exports/raw/calificaciones/2526/calificaciones_bbdd.xlsx",
        bdfi_notes="exports/raw/calificaciones/2526/calificaciones_bdfi.xlsx",
        iweb_notes="exports/raw/calificaciones/2526/calificaciones_iweb.xlsx",
        sibd_notes="exports/raw/calificaciones/2526/calificaciones_sibd.xlsx",
    )
    df_calificaciones = clean_notes_data(
        df_bbdd,
        df_bdfi,
        df_iweb,
        df_sibd,
    )
    df_calificaciones.to_csv("exports/cleaned/df_calificaciones.csv", index=False)

    df_merged = (
        df_calificaciones.merge(
            df_last_connection, on=["email", "subject", "course"], how="outer"
        )
        .merge(df_aiquiz, on=["email", "subject", "course"], how="outer")
        .merge(df_autocorector, on=["email", "subject", "course"], how="outer")
    )

    df_course_2526 = df_merged[df_merged["course"] == "25/26"]
    mapeo_subjects = {
        "bdfi_gisd": "bdfi",
        "bbdd_gib": "bbdd",
    }
    df_course_2526["subject"] = df_course_2526["subject"].replace(mapeo_subjects)

    df_final = df_course_2526[df_course_2526["note"].notna()]
    df_final.to_csv("exports/cleaned/df_merged.csv", index=False)

    return df_final


def train_binary_model(df):
    df["note"] = pd.to_numeric(df["note"], errors="coerce")
    df["passed"] = (df["note"] >= 5.0).astype(int)
    df["last_connection"] = pd.to_datetime(df["last_connection"])
    df["days_since_last_connection"] = (
        pd.Timestamp.today() - df["last_connection"]
    ).dt.days

    subject_means = df.groupby("subject")["passed"].mean()
    subject_means.to_json("exports/subject_mapping.json")
    df["subject_encoded"] = df["subject"].map(subject_means)

    X = df[
        [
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
    ]
    y = df["passed"]

    final_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    eval_metric="logloss",
                    random_state=42,
                    verbosity=0,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    final_pipe.fit(X_train, y_train)
    y_pred = final_pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("--- MODELO BINARIO APROBADO/SUSPENSO ---")
    print(f"Accuracy: {acc * 100:.2f}% (Ideal: lo más cercano a 100.0%)")
    print(f"Precision: {precision:.4f} (Ideal: lo más cercano a 1.0)")
    print(f"Recall: {recall:.4f} (Ideal: lo más cercano a 1.0)")
    print(
        "Matriz de confusión (filas=real, columnas=predicho) [0=suspenso, 1=aprobado]:"
    )
    print(cm)

    final_pipe.fit(X, y)
    joblib.dump(final_pipe, "exports/model.pkl")


def train_regression_model(df):
    df["note"] = pd.to_numeric(df["note"], errors="coerce")
    df = df.dropna(subset=["note"]).copy()

    X = df[
        [
            "autocorector_assignments_count",
            "aiquiz_%_successes",
            "autocorector_min_last_submitted_score",
            "autocorector_median_score",
            "aiquiz_%_difficulty",
            "autocorector_median_attempts",
        ]
    ]
    y = df["note"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                XGBRegressor(
                    random_state=42, verbosity=0, n_jobs=-1, eval_metric="rmse"
                ),
            ),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [3, 4, 5],
        "model__subsample": [0.8, 1.0],
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_pipe = grid_search.best_estimator_
    y_pred = best_pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("--- MEJOR MODELO DE REGRESIÓN (GridSearch) ---")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    print(f"RMSE: {rmse:.4f} (Ideal: lo más cercano a 0.0)")
    print(f"MAE: {mae:.4f} (Ideal: lo más cercano a 0.0)")
    print(f"R²: {r2:.4f} (Ideal: lo más cercano a 1.0)")

    best_pipe.fit(X, y)
    joblib.dump(best_pipe, "exports/model_regression.pkl")


def train_multiclass_model(df):
    df["note"] = pd.to_numeric(df["note"], errors="coerce")
    df = df.dropna(subset=["note"]).copy()

    bins = [-float("inf"), 4.5, 7.0, float("inf")]
    labels = [0, 1, 2]
    df["note_bin"] = pd.cut(df["note"], bins=bins, labels=labels, right=False).astype(
        int
    )

    X = df[
        [
            "autocorector_assignments_count",
            "aiquiz_%_successes",
            "autocorector_min_last_submitted_score",
            "autocorector_median_score",
            "aiquiz_%_difficulty",
            "autocorector_median_attempts",
        ]
    ]
    y = df["note_bin"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                XGBClassifier(
                    random_state=42, verbosity=0, n_jobs=-1, eval_metric="mlogloss"
                ),
            ),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [3, 4, 5],
        "model__subsample": [0.8, 1.0],
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_pipe = grid_search.best_estimator_
    y_pred = best_pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print("\n--- MEJOR MODELO MULTICLASE - 3 tramos (GridSearch) ---")
    print(f"Mejores parámetros: {grid_search.best_params_}")
    print(f"Accuracy: {acc * 100:.2f}% (Ideal: lo más cercano a 100.0%)")
    print(f"Precision (macro): {precision:.4f} (Ideal: lo más cercano a 1.0)")
    print(f"Recall (macro): {recall:.4f} (Ideal: lo más cercano a 1.0)")
    print(
        "Matriz de confusión (filas=real, columnas=predicho) [0=suspenso, 1=aprobado, 2=notable/sobresaliente]:"
    )
    print(cm)

    best_pipe.fit(X, y)
    joblib.dump(best_pipe, "exports/model_multiclass.pkl")


if __name__ == "__main__":
    df = obtain_data()
    train_binary_model(df)
    train_regression_model(df)
    train_multiclass_model(df)
