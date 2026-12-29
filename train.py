import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_PATH = "data/iris.csv"


def main() -> None:
    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    # 2. Preprocess data
    df = df.drop_duplicates().copy()

    feature_cols = [
        "sepal length (cm)",
        "sepal width (cm)",
        "petal length (cm)",
        "petal width (cm)",
    ]
    target_col = "species"

    X = df[feature_cols]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[target_col])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    medians = X_train.median(numeric_only=True)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 3. Train model (tuned Logistic Regression hyperparameters)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # 4. Evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)

    print(f"Samples: {len(df)} (train={len(X_train)}, test={len(X_test)})")
    print(f"Features used: {feature_cols}")
    print(f"Model: {model}")
    print(f"Accuracy: {acc:.4f} ({acc * 100:.2f}%)\n")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()
