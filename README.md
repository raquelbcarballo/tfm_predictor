# Predictor

Este proyecto implementa un pipeline de aprendizaje automático para predecir métricas sobre los estudiantes.

## Estructura del Proyecto

* `trainer.py`: Script principal que procesa los datos crudos, entrena los modelos y los exporta.
* `app.py`: API desarrollada con FastAPI que carga los modelos entrenados para realizar predicciones en tiempo real.
* `loaders/`: Contiene los scripts encargados de la limpieza y agregación de datos por fuente.

## Flujo de Trabajo

### 1. Entrenamiento del Modelo

El script `trainer.py` se encarga de todo el proceso de ETL (Extract, Transform, Load) y entrenamiento. Para ejecutarlo:

```bash
python trainer.py
```

### 2. Ejecución de la API

Una vez generado el modelo, inicia el servidor de la API:

```bash
uvicorn app:app --reload
```

La API estará disponible en `http://127.0.0.1:8000`
