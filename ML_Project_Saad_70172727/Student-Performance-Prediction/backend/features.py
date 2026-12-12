def add_features(X):
    X = X.copy()
    X["Study_Attendance"] = X["Hours_Studied"] * X["Attendance"] / 100
    return X

def risk(score):
    return "High Risk" if score < 60 else "Medium Risk" if score < 70 else "Low Risk"
