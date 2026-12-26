# Pre-entrega: Construcción de un Pipeline de Preprocesamiento Robusto

## Descripción del Dataset y Objetivo
Se utiliza el dataset público del **Titanic** (891 registros), cuyo objetivo es predecir la supervivencia de un pasajero (`Survived`: 0 = No, 1 = Sí) a partir de variables socioeconómicas y demográficas.

- **Variables numéricas (`Age`, `Fare`, `SibSp`, `Parch`)**: Contienen valores nulos en `Age` y distintas escalas de magnitud.
- **Variables categóricas (`Pclass`, `Sex`, `Embarked`)**: Contienen valores nulos en `Embarked` y requieren codificación numérica.

## Arquitectura del Pipeline
Para evitar la **fuga de datos (*data leakage*)**, la división `train_test_split` (80% entrenamiento / 20% prueba, estratificada) se realiza **antes** de ajustar cualquier transformador.

El flujo encapsula todas las etapas en un único objeto `Pipeline` de Scikit-Learn:
1. **`ColumnTransformer`**:
   - **Rama numérica (`num`)**: `SimpleImputer(strategy='median')` $\rightarrow$ `StandardScaler()`.
   - **Rama categórica (`cat`)**: `SimpleImputer(strategy='most_frequent')` $\rightarrow$ `OneHotEncoder(handle_unknown='ignore')`.
2. **Estimador final (`classifier`)**: `LogisticRegression(max_iter=1000, random_state=42)`.
3. **Persistencia e inferencia**: El pipeline entrenado se exporta con `joblib` (`pipeline_titanic.joblib`, excluido de Git mediante `.gitignore`) y se recarga para ejecutar `.predict()` sobre registros nuevos que incluyen valores nulos y categorías no vistas en entrenamiento.

## Estructura del Repositorio
```text
├── pipeline_ml.py      # Script completo con Pipeline, evaluación e inferencia
├── requirements.txt    # Dependencias del proyecto
├── .gitignore          # Exclusión de artefactos *.joblib y caché
└── README.md           # Documentación del dataset y ejecución
