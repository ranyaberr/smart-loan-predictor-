# Smart_Loan_Application

--
---

This project is based on a machine learning loan prediction use case from a data science learning context.

![Machine Learning Project](https://github.com/ranyaberr/LoanApplication_Prediction/blob/main/dphi_bc_advanced.PNG)

[![made-with-python](https://img.shields.io/badge/Made%20with-Python-1f425f.svg)](https://www.python.org/)


# Demo

[link](https://loan-app-prediciton.herokuapp.com/)   [![Website perso.crans.org](https://img.shields.io/website-up-down-green-red/http/perso.crans.org.svg)](http://perso.crans.org/)

![Loan App](https://github.com/ranyaberr/LoanApplication_Prediction/blob/main/loan_app.PNG)
![Loan App Predict](https://github.com/ranyaberr/LoanApplication_Prediction/blob/main/make_pred.PNG)

# Content

A loan application is a process where borrowers provide financial information to a lender in order to request a loan. This information helps the lender evaluate the risk and decide whether to approve or reject the request for credit.

# Problem Statement

A bank needs to automate loan approval decisions using machine learning to improve efficiency and reduce manual work.they want to automate it and increase the bank’s efficiency. After talking around a bit, your name pops up as one of the few data scientists who can make this possible within a limited time. Will you help? 


# Objective

The objective of this project is to build a machine learning model and a web application that predicts whether a loan application should be approved or rejected based on user financial data.

# Evaluation Criteria

Submissions are evaluated using F1 Score.


# Data 

## About the Data
The dataset contains information about Loan Applicants. There are 12 independent columns and 1 dependent column. This dataset includes attributes like Loan ID, gender, if the loan applicant is married or not, the level of education, applicant’s income etc. 

To load the training data in your jupyter notebook, use the below command:

import pandas as pd
```
loan_data  = pd.read_csv("https://raw.githubusercontent.com/dphi-official/Datasets/master/Loan_Data/loan_train.csv" )
```

## Data Description

* Loan_ID: A unique ID assigned to every loan applicant
* Gender: Gender of the applicant (Male, Female)
* Married: The marital status of the applicant (Yes, No)
* Dependents: No. of people dependent on the applicant (0,1,2,3+)
* Education: Education level of the applicant (Graduated, Not Graduated)
* Self_Employed: If the applicant is self-employed or not (Yes, No)
* ApplicantIncome: The amount of income the applicant earns
* CoapplicantIncome: The amount of income the co-applicant earns
* LoanAmount: The amount of loan the applicant has requested for
* Loan_Amount_Term: The  no. of days over which the loan will be paid
* Credit_History: A record of a borrower's responsible repayment of debts (1- has all debts paid, 0- not paid)
* Property_Area : The type of location where the applicant’s property lies (Rural, Semiurban, Urban)

Target:

* Loan_Status: Loan granted or not (Y, N)



## Test Dataset

Load the test data (name it as test_data). You can load the data using the below command.
```
test_data = pd.read_csv('https://raw.githubusercontent.com/dphi-official/Datasets/master/Loan_Data/loan_test.csv')
```
Here the target column is deliberately not there as you need to predict it.

# Author 

[Berroukech Ranya](https://github.com/ranyaberr)

# Licence 

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) 2020

## 🙏 Credits

This project was originally inspired by a machine learning bootcamp project by Ayoub Berdeddouch.

I rebuilt and customized it to improve my skills in machine learning, Flask, and deployment.
