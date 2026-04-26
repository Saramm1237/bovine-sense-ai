"""
Generador de datos simulados de comportamiento bovino.
Simula lecturas de sensores (collar/podómetro) para múltiples vacas
durante varios días, con tres estados posibles: NORMAL, CELO, ENFERMA.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# Semilla para reproducibilidad
np.random.seed(42)

# Parámetros base (valores típicos en literatura zootécnica)
PERFILES = {
    "NORMAL": {
        "pasos_min": (22, 4),         # media, desviación
        "rumia_min_h": (28, 5),       # min de rumia por hora
        "tiempo_echada_h": (12, 2),   # horas echada al día
        "temp_corporal": (38.6, 0.2), # °C
        "monta_freq": (0.1, 0.05),    # eventos/h
        "ingesta_kg": (18, 2),        # kg materia seca/día
        "freq_cardiaca": (65, 5),     # lpm
    },
    "CELO": {
        "pasos_min": (55, 8),         # mucho más activa
        "rumia_min_h": (15, 4),       # rumia disminuye
        "tiempo_echada_h": (6, 1.5),  # menos descanso
        "temp_corporal": (38.9, 0.2),
        "monta_freq": (2.5, 0.8),     # alta frecuencia de monta
        "ingesta_kg": (14, 2),        # come menos
        "freq_cardiaca": (78, 6),
    },
    "ENFERMA": {
        "pasos_min": (8, 3),          # apática
        "rumia_min_h": (10, 4),       # rumia muy baja
        "tiempo_echada_h": (18, 2),   # echada mucho tiempo
        "temp_corporal": (39.8, 0.4), # fiebre
        "monta_freq": (0.0, 0.02),
        "ingesta_kg": (9, 3),         # anorexia
        "freq_cardiaca": (88, 8),     # taquicardia
    },
}

VACAS = [f"COW-{i:03d}" for i in range(401, 421)]  # 20 vacas


def generar_lectura(estado: str) -> dict:
    """Genera una lectura individual basada en el estado fisiológico."""
    p = PERFILES[estado]
    return {
        "pasos_min": max(0, np.random.normal(*p["pasos_min"])),
        "rumia_min_h": max(0, np.random.normal(*p["rumia_min_h"])),
        "tiempo_echada_h": np.clip(np.random.normal(*p["tiempo_echada_h"]), 0, 24),
        "temp_corporal": np.random.normal(*p["temp_corporal"]),
        "monta_freq": max(0, np.random.normal(*p["monta_freq"])),
        "ingesta_kg": max(0, np.random.normal(*p["ingesta_kg"])),
        "freq_cardiaca": max(40, np.random.normal(*p["freq_cardiaca"])),
    }


def generar_dataset(n_dias: int = 30, lecturas_por_dia: int = 24) -> pd.DataFrame:
    """
    Genera un dataset completo con múltiples vacas.
    Cada vaca tiene episodios aleatorios de celo y enfermedad.
    """
    registros = []
    fecha_inicio = datetime.now() - timedelta(days=n_dias)

    for cow_id in VACAS:
        # Definir episodios aleatorios para esta vaca
        # Probabilidades base por hora
        for d in range(n_dias):
            # Cada vaca tiene ~5% probabilidad de estar en celo en un día dado
            # y ~3% de estar enferma
            estado_dia = np.random.choice(
                ["NORMAL", "CELO", "ENFERMA"],
                p=[0.92, 0.05, 0.03]
            )

            for h in range(lecturas_por_dia):
                timestamp = fecha_inicio + timedelta(days=d, hours=h)

                # Variación intra-día (no todas las horas del día son iguales)
                if estado_dia == "CELO" and 6 <= h <= 18:
                    estado = "CELO"
                elif estado_dia == "ENFERMA":
                    estado = "ENFERMA"
                else:
                    estado = "NORMAL"

                lectura = generar_lectura(estado)
                lectura.update({
                    "cow_id": cow_id,
                    "timestamp": timestamp,
                    "estado": estado,
                })
                registros.append(lectura)

    df = pd.DataFrame(registros)
    # Reordenar columnas
    cols = ["cow_id", "timestamp", "estado"] + [
        c for c in df.columns if c not in ["cow_id", "timestamp", "estado"]
    ]
    return df[cols]


if __name__ == "__main__":
    print("Generando dataset simulado...")
    df = generar_dataset(n_dias=30)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/lecturas_bovinas.csv", index=False)

    print(f"✓ Dataset generado: {len(df):,} registros")
    print(f"✓ Vacas: {df['cow_id'].nunique()}")
    print(f"✓ Distribución de estados:")
    print(df["estado"].value_counts())
    print(f"\nGuardado en: data/lecturas_bovinas.csv")
