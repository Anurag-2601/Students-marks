import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------
# Streamlit Page Config
# ------------------------------------------------------
st.set_page_config(
    page_title="Exam Score Prediction",
    layout="wide"
)

st.title("📊 Exam Score Prediction App")
st.write("Upload a dataset and train regression models to predict exam scores.")

# ------------------------------------------------------
# File Upload
# ------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Exam Score CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    # --------------------------------------------------
    # Load Dataset
    # --------------------------------------------------
    data = pd.read_csv(uploaded_file)
    data = data.sample(n=min(1600, len(data)), random_state=42)

    st.subheader("Raw Data Preview")
    st.dataframe(data.head())

    # --------------------------------------------------
    # Data Cleaning
    # --------------------------------------------------
    data = data.dropna(subset=["exam_score"])

    for col in data.columns:
        if data[col].dtype == "object":
            data[col].fillna(data[col].mode()[0], inplace=True)
        else:
            data[col].fillna(data[col].median(), inplace=True)

    # --------------------------------------------------
    # Encode Categorical Variables
    # --------------------------------------------------
    data_encoded = pd.get_dummies(data, drop_first=True)

    # --------------------------------------------------
    # Feature & Target Split
    # --------------------------------------------------
    X = data_encoded.drop("exam_score", axis=1)
    y = data_encoded["exam_score"]

    # --------------------------------------------------
    # Train-Test Split
    # --------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # ==================================================
    # Linear Regression
    # ==================================================
    lin_reg = LinearRegression()
    lin_reg.fit(X_train, y_train)
    y_pred_lr = lin_reg.predict(X_test)

    # ==================================================
    # Ridge Regression
    # ==================================================
    ridge = Ridge()
    param_grid_ridge = {"alpha": [0.01, 0.1, 1, 10, 100]}

    grid_ridge = GridSearchCV(
        ridge,
        param_grid_ridge,
        cv=5,
        scoring="r2"
    )

    grid_ridge.fit(X_train, y_train)
    best_ridge = grid_ridge.best_estimator_
    y_pred_ridge = best_ridge.predict(X_test)

    # ==================================================
    # Support Vector Regression
    # ==================================================
    pipeline_svr = Pipeline([
        ("scaler", StandardScaler()),
        ("svr", SVR())
    ])

    param_grid_svr = {
        "svr__kernel": ["rbf", "linear"],
        "svr__C": [1, 10, 100],
        "svr__gamma": ["scale", 0.01, 0.1],
        "svr__epsilon": [0.1, 0.2, 0.5]
    }

    grid_svr = GridSearchCV(
        pipeline_svr,
        param_grid_svr,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )

    grid_svr.fit(X_train, y_train)
    best_svr = grid_svr.best_estimator_
    y_pred_svr = best_svr.predict(X_test)

    # --------------------------------------------------
    # Model Results
    # --------------------------------------------------
    st.subheader("📈 Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Linear Regression")
        st.write("MAE:", mean_absolute_error(y_test, y_pred_lr))
        st.write("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lr)))
        st.write("R²:", r2_score(y_test, y_pred_lr))

    with col2:
        st.markdown("### Ridge Regression")
        st.write("Best Alpha:", grid_ridge.best_params_["alpha"])
        st.write("R²:", r2_score(y_test, y_pred_ridge))

    with col3:
        st.markdown("### SVR")
        st.write("R²:", r2_score(y_test, y_pred_svr))

    # --------------------------------------------------
    # Cross Validation
    # --------------------------------------------------
    cv_scores = cross_val_score(
        best_svr,
        X_train,
        y_train,
        cv=5,
        scoring="r2"
    )

    st.subheader("🔁 Cross Validation")
    st.write("SVR Mean R²:", cv_scores.mean())

    # --------------------------------------------------
    # Prediction Example
    # --------------------------------------------------
    st.subheader("🎯 Sample Prediction")

    new_student = X.iloc[[0]].copy()
    predicted_score = best_svr.predict(new_student)

    st.success(f"Predicted Exam Score: {predicted_score[0]:.2f}")

else:
    st.info("Please upload a CSV file to begin.")
