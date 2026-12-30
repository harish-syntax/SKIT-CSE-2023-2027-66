import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from atm_zone_config import (
    FEATURES,
    INPUT_FILE,
    RANDOM_STATE,
    TARGET,
    build_model_pipeline,
    grouped_feature_importances,
)


def main():
    # Load ML-ready dataset
    df = pd.read_csv(INPUT_FILE)

    X = df[FEATURES]
    y = df[TARGET]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Create Random Forest baseline model with shared one-hot preprocessing
    model = build_model_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        )
    )

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)

    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)

    print("Random Forest Baseline Model")
    print("-" * 35)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Number of features: {len(FEATURES)}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(cm)

    print("\nFeature Importance (grouped by original feature):")
    for feature, importance in grouped_feature_importances(model).items():
        print(f"{feature}: {importance:.4f}")

    print("\nN_estimators Comparison:")

    for n in [50, 100, 200, 300]:
        test_model = build_model_pipeline(
            RandomForestClassifier(
                n_estimators=n,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            )
        )

        test_model.fit(X_train, y_train)
        test_pred = test_model.predict(X_test)

        test_accuracy = accuracy_score(y_test, test_pred)

        print(f"{n} trees -> Accuracy: {test_accuracy:.4f}")

    print("\nRandom Forest Hyperparameter Tuning:")

    param_grid = {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
    }

    grid_search = GridSearchCV(
        build_model_pipeline(
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                class_weight="balanced",
            )
        ),
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
    )

    grid_search.fit(X_train, y_train)

    print(f"Best Parameters: {grid_search.best_params_}")
    print(f"Best Cross-Validation Accuracy: {grid_search.best_score_:.4f}")

    tuned_model = grid_search.best_estimator_

    tuned_pred = tuned_model.predict(X_test)
    tuned_accuracy = accuracy_score(y_test, tuned_pred)

    print(f"Tuned Model Test Accuracy: {tuned_accuracy:.4f}")


if __name__ == "__main__":
    main()