import numpy as np
from sklearn.model_selection import train_test_split

from src.utils.data_loader import load_data
from src.utils.feature_engineering import prepare_features
from src.utils.metrics import calculate_metrics
from src.models.radius_knn import build_radius_knn


def execute_training():
    path = "data/raw/sao-paulo-properties-april-2019.csv"

    df = load_data(path)

    print("Base original:")
    print(df.shape)
    print(df.columns.tolist())
    print(df.head())

    X, y = prepare_features(df)

    print("Depois do tratamento:")
    print("Shape X:", X.shape)
    print("Shape y:", y.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = build_radius_knn(radius=0.20)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mask = ~np.isnan(y_pred)

    print("Total de previsões:", len(y_pred))
    print("Previsões válidas:", mask.sum())
    print("Previsões sem vizinho:", len(y_pred) - mask.sum())

    y_test_valid = y_test[mask]
    y_pred_valid = y_pred[mask]

    calculate_metrics(y_test_valid, y_pred_valid)