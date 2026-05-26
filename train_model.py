"""
Retrain the loan model (run once after changing features or updating sklearn).

  python train_model.py
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

TRAIN_URL = (
    "https://raw.githubusercontent.com/dphi-official/Datasets/master/"
    "Loan_Data/loan_train.csv"
)
MODEL_PATH = Path("models/loan_model_bundle.pickle")


def load_and_prepare_train() -> tuple[pd.DataFrame, pd.Series]:
    loan = pd.read_csv(TRAIN_URL, index_col=False)
    if "Unnamed: 0" in loan.columns:
        loan = loan.drop(columns=["Unnamed: 0"])

    loan["Dependents"] = loan["Dependents"].replace("3+", 3)
    for col in ["Gender", "Married", "Dependents", "Self_Employed", "Credit_History"]:
        loan[col] = loan[col].fillna(loan[col].mode()[0])
    loan["Loan_Amount_Term"] = loan["Loan_Amount_Term"].fillna(
        loan["Loan_Amount_Term"].mode()[0]
    )
    loan["LoanAmount"] = loan["LoanAmount"].fillna(loan["LoanAmount"].median())

    loan["LoanAmount_log"] = np.log(loan["LoanAmount"])
    loan = loan.drop(columns=["Loan_ID"])
    y = loan["Loan_Status"]

    train = loan.copy()
    train["Total_Income"] = train["ApplicantIncome"] + train["CoapplicantIncome"]
    train["Total_Income_log"] = np.log(train["Total_Income"])
    train["EMI"] = train["LoanAmount"] / train["Loan_Amount_Term"]
    train["Balance Income"] = train["Total_Income"] - (train["EMI"] * 1000)
    train = train.drop(
        columns=["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
    )
    train = pd.get_dummies(train)
    X = train.drop(columns=["Loan_Status"])
    return X, y


def main() -> None:
    X, y = load_and_prepare_train()
    model = LogisticRegression(max_iter=2000, random_state=1)
    f1_scores = cross_val_score(model, X, y, cv=5, scoring="f1")
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    bundle = {"model": model, "feature_columns": list(X.columns)}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved {MODEL_PATH}")
    print(f"Features: {len(bundle['feature_columns'])}")
    print(f"Mean F1 (5-fold CV): {f1_scores.mean():.3f}")


if __name__ == "__main__":
    main()
