# ==============================
# Titanic Survival Prediction
# KNN + GridSearchCV + Pipeline
# ==============================

import pandas as pd
import seaborn as sns
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

# ------------------------------
# 1. Load Dataset
# ------------------------------
def load_data():
    df = sns.load_dataset('titanic')
    df = df[['survived','pclass','sex','age','sibsp','parch','fare','embarked']]
    return df


# ------------------------------
# 2. Preprocessing
# ------------------------------
def preprocess(df):
    # Handle missing values
    df['age'] = df['age'].fillna(df['age'].mean())
    df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

    # One-hot encoding (sex)
    df = pd.get_dummies(df, columns=['sex'], drop_first=True)

    # Label encoding (embarked)
    le = LabelEncoder()
    df['embarked'] = le.fit_transform(df['embarked'])

    return df


# ------------------------------
# 3. Train Model
# ------------------------------
def train_model(X_train, y_train):
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsClassifier())
    ])

    param_grid = {
        'knn__n_neighbors': list(range(1, 31)),
        'knn__weights': ['uniform', 'distance'],
        'knn__metric': ['euclidean', 'manhattan', 'minkowski']
    }

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=10,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    return grid


# ------------------------------
# 4. Evaluate Model
# ------------------------------
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("\n===== MODEL PERFORMANCE =====")
    print("Best Parameters:", model.best_params_)
    print("Accuracy:", accuracy_score(y_test, y_pred) * 100)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# ------------------------------
# 5. Predict New Sample
# ------------------------------
def predict_sample(model):
    # Example passenger:
    # pclass=3, age=25, sibsp=0, parch=0, fare=7.25, embarked=S, male=1

    sample = np.array([[3, 25, 0, 0, 7.25, 2, 1]])

    prediction = model.predict(sample)

    print("\n===== SAMPLE PREDICTION =====")
    print("Prediction:", "Survived" if prediction[0] == 1 else "Not Survived")


# ------------------------------
# 6. Main Function
# ------------------------------
def main():
    # Load data
    df = load_data()

    # Preprocess
    df = preprocess(df)

    # Features & target
    X = df.drop('survived', axis=1)
    y = df['survived']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Train
    model = train_model(X_train, y_train)

    # Evaluate
    evaluate_model(model, X_test, y_test)

    # Predict new sample
    predict_sample(model)


# ------------------------------
# Run Project
# ------------------------------
if __name__ == "__main__":
    main()