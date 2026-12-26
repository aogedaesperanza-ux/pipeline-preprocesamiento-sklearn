import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL_DATASET = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
MODEL_PATH = "pipeline_titanic.joblib"


def cargar_datos(url: str) -> tuple[pd.DataFrame, pd.Series]:
    """Carga el dataset y separa features (X) de la variable objetivo (y)."""
    df = pd.read_csv(url)

    features_numericas = ["Age", "Fare", "SibSp", "Parch"]
    features_categoricas = ["Pclass", "Sex", "Embarked"]

    X = df[features_numericas + features_categoricas].copy()
    # Pclass se trata como categoría nominal para one-hot encoding
    X["Pclass"] = X["Pclass"].astype(str)
    y = df["Survived"]

    return X, y


def construir_pipeline() -> Pipeline:
    """Construye el Pipeline completo con ColumnTransformer y estimador final."""
    columnas_numericas = ["Age", "Fare", "SibSp", "Parch"]
    columnas_categoricas = ["Pclass", "Sex", "Embarked"]

    # Pipeline numérico: imputación por mediana + escalado estándar
    pipeline_numerico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    # Pipeline categórico: imputación por moda + OneHotEncoder robusto
    pipeline_categorico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # ColumnTransformer que integra ambos flujos de preprocesamiento
    preprocesador = ColumnTransformer(
        transformers=[
            ("num", pipeline_numerico, columnas_numericas),
            ("cat", pipeline_categorico, columnas_categoricas),
        ]
    )

    # Pipeline final: preprocesador + modelo de clasificación
    pipeline_completo = Pipeline(
        steps=[
            ("preprocessor", preprocesador),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    return pipeline_completo


def ejecutar_flujo() -> None:
    print("1. Cargando datos...")
    X, y = cargar_datos(URL_DATASET)

    # Split ANTES de cualquier fit/transform para evitar data leakage
    print("2. Dividiendo datos en Train (80%) y Test (20%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("3. Entrenando Pipeline completo...")
    pipeline = construir_pipeline()
    pipeline.fit(X_train, y_train)

    print("4. Evaluando en conjunto de prueba...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"   -> Accuracy en Test: {acc:.4f}\n")
    print("Reporte de clasificación:")
    print(classification_report(y_test, y_pred))

    print(f"5. Exportando pipeline entrenado a '{MODEL_PATH}' con joblib...")
    joblib.dump(pipeline, MODEL_PATH)

    # Validación de inferencia sobre nuevos datos (incluyendo nulos y categoría desconocida)
    print("6. Probando .predict() sobre nuevos registros...")
    pipeline_cargado = joblib.load(MODEL_PATH)
    nuevos_datos = pd.DataFrame(
        [
            {
                "Age": 28.0,
                "Fare": 52.5,
                "SibSp": 0,
                "Parch": 0,
                "Pclass": "1",
                "Sex": "female",
                "Embarked": "C",
            },
            {
                "Age": None,          # Nulo: será imputado automáticamente
                "Fare": 10.0,
                "SibSp": 1,
                "Parch": 0,
                "Pclass": "3",
                "Sex": "male",
                "Embarked": "DESCONOCIDO",  # Categoría nueva: manejada por handle_unknown='ignore'
            },
        ]
    )
    predicciones = pipeline_cargado.predict(nuevos_datos)
    print(f"   -> Predicciones para nuevos datos (0=No sobrevivió, 1=Sobrevivió): {predicciones}")


if __name__ == "__main__":
    ejecutar_flujo()
