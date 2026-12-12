# AI-Based Student Performance Prediction and Early Warning System

An end-to-end machine learning web application that predicts a student's examination score, classifies academic risk, identifies major improvement factors, and maintains student prediction history.


 [![Typing SVG](https://readme-typing-svg.demolab.com/?lines=Click+on+LinkButton+👇;To+Get+Predictions👇)](https://git.io/typing-svg)
 
 [![AI-Based Student Performance Prediction and Early Warning System](https://img.shields.io/badge/View%20POINT_OF_SALE-Click%20HERE-0A66C2?style=for-the-badge&logo=github&logoColor=white)](https://student-performance-prediction-vfe8.onrender.com/)

 ---

## Overview

Students are often identified only after their academic performance has declined. This project provides an early-screening dashboard for teachers to:

- Predict an examination score.
- Classify academic risk as Low, Medium or High.
- View the factors most likely to improve the score.
- Register students and store prediction history.
- Review a dashboard of students requiring attention.

This system is a screening aid. It does not replace a teacher's judgment and should not be used as an official grading or admission decision system.

## Technologies

| Area | Technology |
|---|---|
| Machine learning | Python, Scikit-learn, Pandas, NumPy, Joblib |
| Web backend | Flask, Gunicorn |
| Frontend | React, Chart.js, Babel |
| Database | PostgreSQL, Neon for free cloud hosting |
| Hosting | Render |
| Notebook analysis | Jupyter, Matplotlib |

## Dataset

The project uses the public [Student Performance Factors dataset](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors).

- 6,607 records
- 19 input features
- Target: `Exam_Score`
- 0 duplicate records
- Missing values exist in Teacher Quality, Parental Education Level and Distance from Home

The proposal mentioned GPA, assignments, quizzes, midterms and failed subjects, but the dataset does not contain these fields. The application therefore uses the available 19 features; `Previous_Scores` is the closest available academic-history feature.

## Project Workflow

1. Removed one record with an impossible score above 100.
2. Split data into 80% training and 20% testing data: 5,284 and 1,322 records.
3. Used `random_state=42`.
4. Applied median imputation to numeric features.
5. Applied most-frequent imputation to categorical features.
6. Applied `StandardScaler` to numeric features.
7. Applied one-hot encoding to categorical features.
8. Engineered `Study_Attendance = Hours_Studied × Attendance / 100`.
9. Kept plausible IQR outliers in the training data.
10. Added preprocessing and modelling steps inside a Pipeline to prevent data leakage.

## Model Evaluation

| Model | CV MAE | Train R2 | Test MAE | Test MSE | Test RMSE | Test R2 |
|---|---:|---:|---:|---:|---:|---:|
| Linear Regression | 0.514 | 0.711 | 0.418 | 2.317 | 1.522 | 0.825 |
| Random Forest | 1.127 | 0.877 | 0.987 | 3.501 | 1.871 | 0.735 |
| Decision Tree | 1.559 | 0.659 | 1.455 | 5.338 | 2.310 | 0.596 |

Linear Regression was selected using 5-fold cross-validation MAE. It achieved:

- Test MAE: `0.418` marks
- Test RMSE: `1.522` marks
- Test R²: `0.825`
- Overall risk-category accuracy: `96.7%`

Risk categorization is a project-defined screening rule, not an official grading standard:

| Predicted score | Risk |
|---:|---|
| Below 60 | High Risk |
| 60 to below 70 | Medium Risk |
| 70 or above | Low Risk |

The High Risk test group contains only 12 students, so its evaluation metrics are less reliable than the larger categories.

## Key Features

- Student registration and search
- Machine learning score prediction
- High, medium and low risk classification
- What-if improvement factors
- Prediction history and line chart
- Dashboard of students requiring attention
- Automatic PostgreSQL table creation
- Environment-variable-based database configuration

## Project Structure

```text
Student-Performance-Prediction/
├── backend/
│   ├── app.py
│   ├── features.py
│   ├── model.joblib
│   ├── requirements.txt
│   ├── Procfile
│   └── static/
│       └── index.html
├── dataset/
│   └── StudentPerformanceFactors.csv
├── notebook/
│   ├── Student_Performance_ML.ipynb
│   └── results.json
├── screenshots/
├── render.yaml
└── README.md
```

## Run Locally

### Requirements

- Python 3.12
- PostgreSQL, or a free Neon PostgreSQL database

### Installation

```powershell
cd backend
python -m pip install -r requirements.txt
```

Create a `.env` file locally or set environment variables in PowerShell:

```powershell
$env:DATABASE_URL="postgresql://username:password@host/database?sslmode=require"
python app.py
```

Open `http://127.0.0.1:5000`.

The app can also use separate local variables:

```powershell
$env:DB_HOST="localhost"
$env:DB_PORT="5432"
$env:DB_NAME="student_performance"
$env:DB_USER="postgres"
$env:DB_PASSWORD="your-local-password"
$env:DB_SSLMODE="prefer"
```

Never commit `.env` files or database passwords to GitHub.

## Free Deployment with Render and Neon

This repository is linked to Neon project `shiny-poetry-97360849` in organization `org-old-flower-85347897`. Neon configuration is stored in `neon.ts`; local credentials are stored in the ignored `.env.local` file.

### 1. Create a Neon PostgreSQL database

1. Create a free account at https://neon.com.
2. Create a new project and database.
3. Copy the generated PostgreSQL connection string.
4. Do not publish or commit this connection string.

### 2. Push the project to GitHub

```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Confirm that `.env`, credentials and local virtual environments are not included.

### 3. Create the Render web service

1. Create a free account at https://render.com.
2. Select **New > Blueprint**.
3. Connect the GitHub repository.
4. Render reads `render.yaml` from the project root.
5. Set `DATABASE_URL` to the Neon connection string when prompted.
6. Deploy the service.

Render uses this production command:

```text
gunicorn app:app
```

### 4. Verify deployment

1. Open the public Render URL.
2. Register a sample student.
3. Submit a prediction.
4. Check that the prediction and dashboard appear correctly.

Free Render services may sleep after inactivity. Free provider limits can change. Neon is used for persistent PostgreSQL data.

## Environment Variables

| Variable | Required | Purpose |
|---|---:|---|
| `DATABASE_URL` | Production | PostgreSQL connection string |
| `PORT` | Render provides it | Web service listen port |
| `DB_HOST` | Local only | PostgreSQL host |
| `DB_PORT` | Local only | PostgreSQL port |
| `DB_NAME` | Local only | Database name |
| `DB_USER` | Local only | PostgreSQL username |
| `DB_PASSWORD` | Local only | PostgreSQL password |
| `DB_SSLMODE` | Optional | PostgreSQL SSL mode |

Use Render's Environment settings for secrets. Never place real credentials in source code or screenshots.

## Limitations

- Data comes from one public dataset rather than University of Lahore student records.
- The model has not been validated on local university students.
- Risk thresholds are illustrative and user-defined.
- There is no authentication or role system.
- This is a demonstration and screening tool, not an official academic decision system.

## Academic Context

The project compares Linear Regression, Random Forest and Decision Tree regressors. Linear Regression was selected because it achieved the lowest cross-validation MAE and performed strongly on test data. Leading permutation-importance factors included Attendance, Hours Studied and Access to Resources.


## Contributing
Contributions, suggestions, and feature requests are welcome. Feel free to fork the repository, create a new branch, and submit a pull request.


## License
This project is licensed under the ![MIT License](https://img.shields.io/badge/MIT-License-blue?style=for-the-badge&logo=MIT-License)
- For academic and educational use.


## support
- GitHub Issues - Bug reports and feature requests
- GitHub Discussions - Questions and community chat
- Reach out via:
  
[![Gmail](https://img.shields.io/badge/Gmail-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:saadsarfraz.se@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-blue?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/saad-sarfraz-389450350/)
[![Twitter / X](https://img.shields.io/badge/X-black?style=for-the-badge&logo=x)](https://x.com/Saadsarfraz438)

