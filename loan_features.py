"""Build model features from loan application form data."""
import numpy as np
import pandas as pd

# Form values (uppercase) -> training CSV values
_GENDER = {"MALE": "Male", "FEMALE": "Female"}
_MARRIED = {"YES": "Yes", "NO": "No"}
_EDUCATION = {"GRADUATED": "Graduate", "NOT GRADUATED": "Not Graduate"}
_SELF_EMPLOYED = {"YES": "Yes", "NO": "No"}
_PROPERTY = {"RURAL": "Rural", "SEMIRURAL": "Semiurban", "URBAN": "Urban"}


def _norm(value: str) -> str:
    return str(value).strip().upper()


def form_to_row(form: dict) -> dict:
    """Map HTML form fields to one row matching the training dataset."""
    dependents = form["dependents"].strip()
    if dependents == "3+":
        dependents = 3
    else:
        dependents = int(dependents)

    return {
        "Gender": _GENDER[_norm(form["genders_type"])],
        "Married": _MARRIED[_norm(form["marital_status"])],
        "Dependents": dependents,
        "Education": _EDUCATION[_norm(form["education_status"])],
        "Self_Employed": _SELF_EMPLOYED[_norm(form["self_employment"])],
        "ApplicantIncome": float(form["applicantIncome"]),
        "CoapplicantIncome": float(form["coapplicantIncome"]),
        "LoanAmount": float(form["loan_amnt"]),
        "Loan_Amount_Term": float(form["term_d"]),
        "Credit_History": float(form["credit_history"]),
        "Property_Area": _PROPERTY[_norm(form["property_area"])],
    }


def engineer_features(row: dict) -> dict:
    """Same derived columns as the Jupyter notebook (after FE section)."""
    total_income = row["ApplicantIncome"] + row["CoapplicantIncome"]
    emi = row["LoanAmount"] / row["Loan_Amount_Term"]
    return {
        **row,
        "LoanAmount_log": np.log(row["LoanAmount"]),
        "Total_Income": total_income,
        "Total_Income_log": np.log(total_income),
        "EMI": emi,
        "Balance Income": total_income - (emi * 1000),
    }


def row_to_model_frame(row: dict) -> pd.DataFrame:
    """One-hot encode and align columns for the saved model."""
    engineered = engineer_features(row)
    base = pd.DataFrame([engineered])
    base = base.drop(
        columns=["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
    )
    return pd.get_dummies(base)


def align_features(frame: pd.DataFrame, feature_columns: list) -> pd.DataFrame:
    """Ensure inference matrix matches training column order (missing cols = 0)."""
    return frame.reindex(columns=feature_columns, fill_value=0)
