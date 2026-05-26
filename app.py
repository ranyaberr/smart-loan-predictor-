import pickle
from pathlib import Path

import flask

from loan_features import align_features, form_to_row, row_to_model_frame

MODEL_PATH = Path("models/loan_model_bundle.pickle")

with open(MODEL_PATH, "rb") as f:
    _bundle = pickle.load(f)

MODEL = _bundle["model"]
FEATURE_COLUMNS = _bundle["feature_columns"]

app = flask.Flask(__name__, template_folder="templates")


@app.route("/")
def main():
    return flask.render_template("index.html")


@app.route("/report")
def report():
    return flask.render_template("report.html")


@app.route("/jointreport")
def jointreport():
    return flask.render_template("jointreport.html")


@app.route("/Loan_Application", methods=["GET", "POST"], endpoint="Loan_Application")
def loan_application():
    if flask.request.method == "GET":
        return flask.render_template("Loan_Application.html")

    form = flask.request.form
    row = form_to_row(form)
    features = align_features(row_to_model_frame(row), FEATURE_COLUMNS)
    approved = int(MODEL.predict(features)[0]) == 1

    output = {
        "Applicant Income": row["ApplicantIncome"],
        "Co-Applicant Income": row["CoapplicantIncome"],
        "Loan Amount": row["LoanAmount"],
        "Loan Amount Term": int(row["Loan_Amount_Term"]),
        "Credit History": int(row["Credit_History"]),
        "Gender": row["Gender"],
        "Marital Status": row["Married"],
        "Education Level": row["Education"],
        "No of Dependents": form["dependents"],
        "Self Employment": row["Self_Employed"],
        "Property Area": row["Property_Area"],
        "Total Income": round(row["ApplicantIncome"] + row["CoapplicantIncome"], 2),
        "EMI": round(row["LoanAmount"] / row["Loan_Amount_Term"], 2),
    }

    if approved:
        result = "Congratulations! Your loan application has been approved."
    else:
        result = "Unfortunately, your loan application has been denied."

    return flask.render_template(
        "Loan_Application.html",
        original_input=output,
        result=result,
    )


if __name__ == "__main__":
    app.run(debug=True)
