"""
Entrenamiento del modelo de clasificación del estado bovino.
Usa Random Forest por ser robusto, interpretable y manejar bien
el desbalance de clases típico en este problema.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

FEATURES = [
    "pasos_min",
    "rumia_min_h",
    "tiempo_echada_h",
    "temp_corporal",
    "monta_freq",
    "ingesta_kg",
    "freq_cardiaca",
]


def entrenar():
    print("Cargando datos...")
    df = pd.read_csv("data/lecturas_bovinas.csv")

    X = df[FEATURES]
    y = df["estado"]

    # Codificar etiquetas
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Split estratificado para mantener proporciones
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    print(f"Entrenando Random Forest...")
    print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

    # class_weight='balanced' compensa el desbalance
    modelo = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    modelo.fit(X_train, y_train)

    # Evaluación
    y_pred = modelo.predict(X_test)
    print("\n=== Reporte de Clasificación ===")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("=== Matriz de Confusión ===")
    cm = confusion_matrix(y_test, y_pred)
    print(f"{'':12}" + "".join(f"{c:>10}" for c in le.classes_))
    for i, c in enumerate(le.classes_):
        print(f"{c:12}" + "".join(f"{v:>10}" for v in cm[i]))

    # Importancia de features
    print("\n=== Importancia de variables ===")
    imp = pd.Series(modelo.feature_importances_, index=FEATURES).sort_values(
        ascending=False
    )
    for f, v in imp.items():
        print(f"  {f:<20} {v:.4f}")

    # Guardar
    os.makedirs("models", exist_ok=True)
    joblib.dump(modelo, "models/modelo_bovino.pkl")
    joblib.dump(le, "models/encoder.pkl")
    print("\n✓ Modelo guardado en: models/modelo_bovino.pkl")
    print("✓ Encoder guardado en: models/encoder.pkl")


def predecir(features_dict: dict) -> dict:
    """Función auxiliar para predecir desde otros módulos."""
    modelo = joblib.load("models/modelo_bovino.pkl")
    le = joblib.load("models/encoder.pkl")
    X = pd.DataFrame([features_dict])[FEATURES]
    pred = modelo.predict(X)[0]
    proba = modelo.predict_proba(X)[0]
    return {
        "estado": le.inverse_transform([pred])[0],
        "confianza": float(proba.max()),
        "probabilidades": {
            cls: float(p) for cls, p in zip(le.classes_, proba)
        },
    }


if __name__ == "__main__":
    entrenar()
