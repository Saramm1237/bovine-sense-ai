# 🐄 Bovine Sense AI

Aplicación web de monitoreo bovino con Machine Learning y Gemelo Digital 3D.
Detecta automáticamente vacas en **celo** o con **posibles enfermedades** a partir
de lecturas simuladas de sensores corporales (collares/podómetros).

## ✨ Funcionalidades

- **📊 Dashboard general** — Estado del rebaño completo, KPIs y gráficos.
- **🐮 Análisis individual** — Histórico de cada vaca con detección de episodios.
- **🧬 Gemelo Digital 3D** — Modelo interactivo Three.js que refleja el estado fisiológico.
- **🚨 Alertas activas** — Lista priorizada de vacas que requieren atención.

## 📦 Instalación

```bash
pip install -r requirements.txt
```

## 🚀 Uso (3 pasos)

```bash
# 1. Generar datos simulados (14,400 lecturas, 20 vacas, 30 días)
python data_generator.py

# 2. Entrenar el modelo Random Forest
python ml_model.py

# 3. Lanzar la app
streamlit run app.py
```

La app se abre en `http://localhost:8501`.

## 🧠 El modelo

**Random Forest** clasifica el estado fisiológico (NORMAL / CELO / ENFERMA)
a partir de 7 variables de comportamiento:

| Variable | Descripción |
|---|---|
| `pasos_min` | Actividad locomotora |
| `rumia_min_h` | Tiempo de rumia por hora |
| `tiempo_echada_h` | Horas de descanso |
| `temp_corporal` | Temperatura (°C) |
| `monta_freq` | Frecuencia de monta (clave para celo) |
| `ingesta_kg` | Materia seca consumida |
| `freq_cardiaca` | Latidos por minuto |

**Métricas:** ~100% accuracy en test (problema bien separable con datos sintéticos).
En producción real con sensores físicos las métricas serían más conservadoras.

## 🧬 Gemelo Digital

El modelo 3D refleja:
- **Color del cuerpo** según estado (sano / activo / apagado)
- **Velocidad de animación** (apatía vs hiperactividad)
- **Respiración** (más rápida en enfermedad)
- **Anillo de alerta flotante** en CELO o ENFERMA
- **Frecuencia cardíaca** animada en el panel lateral

Controles: arrastrar para rotar, rueda del ratón para zoom.

## 📁 Estructura

```
bovine_app/
├── data_generator.py   # Genera datos sintéticos
├── ml_model.py         # Entrena el Random Forest
├── digital_twin.py     # Componente Three.js
├── app.py              # App Streamlit (entry point)
├── requirements.txt
├── data/
│   └── lecturas_bovinas.csv
└── models/
    ├── modelo_bovino.pkl
    └── encoder.pkl
```

## 🔬 Próximos pasos sugeridos

- Conectar a sensores reales vía MQTT/HTTP
- Añadir histórico de inseminaciones para predecir ventana fértil
- Modelo LSTM para detectar tendencias temporales
- Integración con WhatsApp/Telegram para alertas
