# Predicting WAEC Pass Likelihood Among Nigerian Secondary School Students

### A Data-Driven Machine Learning Approach

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

## Project Overview

This project uses **data science and machine learning** to investigate factors associated with the likelihood of Nigerian secondary school students passing the **West African Senior School Certificate Examination (WAEC)**.

A synthetic dataset containing **2,000 student records and 19 variables** was analysed. The project examines academic performance, study behaviour, attendance, school characteristics, learning environment, and socioeconomic factors.

A **Logistic Regression** model was developed to predict whether a student would **Pass or Fail** and to estimate the student's probability of passing.

> **Important:** The dataset used in this project is synthetic. Therefore, the results demonstrate a machine-learning methodology and should not be interpreted as evidence about actual Nigerian WAEC outcomes.

---

## Objectives

The main objectives of the project were to:

* Explore factors associated with WAEC Pass and Fail outcomes.
* Analyse student academic and behavioural patterns.
* Prepare educational data for machine learning.
* Develop a binary classification model.
* Evaluate model performance using classification metrics.
* Estimate individual students' probability of passing.
* Interpret important features influencing model predictions.
* Explore how predictive modelling could support early academic intervention.

---

## Dataset

The dataset contains **2,000 synthetic student records** and **19 variables**.

### Main Variables

| Category                | Variables                                                               |
| ----------------------- | ----------------------------------------------------------------------- |
| Student Characteristics | Age, Gender, State                                                      |
| Academic Factors        | Previous Mock Score, Mathematics CA Score, English CA Score             |
| Behavioural Factors     | Study Hours Per Week, Attendance Rate, Previous Failures, Extra Lessons |
| School Factors          | School Type, Teacher-Student Ratio, School Resources                    |
| Learning Environment    | Study Environment, Internet Access                                      |
| Socioeconomic Factors   | Parental Education, Household Income Level                              |
| Target                  | WAEC Pass                                                               |

`StudentID` was excluded from the predictive features because it is an identifier rather than a meaningful predictor.

---

## Exploratory Data Analysis

The dataset contained:

* **1,475 Pass students (73.75%)**
* **525 Fail students (26.25%)**

The analysis revealed noticeable differences between students who passed and those who failed.

| Variable                    |   Fail |   Pass |
| --------------------------- | -----: | -----: |
| Average Study Hours/Week    |   9.51 |  17.45 |
| Average Attendance          | 72.30% | 86.40% |
| Average Previous Mock Score |  56.86 |  82.62 |
| Average Previous Failures   |   0.88 |   0.07 |
| Average Mathematics CA      |  61.01 |  88.10 |
| Average English CA          |  62.40 |  88.00 |

These findings suggest that academic preparation, attendance, study behaviour, and previous performance were important patterns in the dataset.

---

## Data Preprocessing

The dataset was prepared using a Scikit-learn preprocessing pipeline.

### Steps

1. Separated predictors from the target variable.
2. Removed `StudentID` from the predictive features.
3. Handled **310 missing ParentalEducation values** by assigning them to an `Unknown` category.
4. Standardised numerical variables using `StandardScaler`.
5. Applied One-Hot Encoding to categorical variables.
6. Split the dataset into training and testing sets.
7. Used stratification to preserve the Pass/Fail distribution.

### Dataset Split

* **Training:** 1,600 students (80%)
* **Testing:** 400 students (20%)
* **Random State:** 42

The original **17 predictor variables** were transformed into **66 machine-learning features** after preprocessing.

---

## Machine Learning Model

### Logistic Regression

Logistic Regression was selected as the classification algorithm because the target variable has two possible outcomes:

* Pass
* Fail

The model was also suitable because it provides probability estimates using `predict_proba()`.

This allowed the project to go beyond simple Pass/Fail classification and estimate the **likelihood of passing** for individual students.

---

## Model Performance

The Logistic Regression model achieved:

| Metric   |    Result |
| -------- | --------: |
| Accuracy | **85.5%** |
| ROC-AUC  | **0.914** |

### Classification Report

| Class | Precision | Recall | F1-score |
| ----- | --------: | -----: | -------: |
| Fail  |      0.73 |   0.70 |     0.72 |
| Pass  |      0.90 |   0.91 |     0.90 |

### Confusion Matrix

| Actual / Predicted | Fail | Pass |
| ------------------ | ---: | ---: |
| Fail               |   74 |   31 |
| Pass               |   27 |  268 |

The model correctly identified **268 of the 295 students who passed** and **74 of the 105 students who failed** in the test dataset.

---

## Pass Probability Prediction

One of the key features of this project is the ability to estimate an individual student's probability of passing.

Examples from the model include:

| Student | Actual | Predicted | Pass Probability |
| ------- | ------ | --------- | ---------------: |
| STU0803 | Fail   | Fail      |            5.16% |
| STU1741 | Pass   | Fail      |           22.45% |
| STU0142 | Pass   | Pass      |           98.53% |
| STU1937 | Pass   | Pass      |           98.81% |
| STU1338 | Pass   | Pass      |           98.66% |

These probability estimates could potentially support an **early-warning system** by helping schools identify students who may require additional academic support.

However, these are model estimates and **not guarantees of examination outcomes**.

---

## Important Features

Some of the stronger Logistic Regression coefficients included:

| Feature                 | Coefficient |
| ----------------------- | ----------: |
| Household Income — High |      +0.678 |
| Previous Mock Score     |      +0.660 |
| Previous Failures       |      −0.537 |
| School Resources — Poor |      −0.529 |
| School Type — Private   |      +0.484 |

The positive coefficient for Previous Mock Score agrees with the exploratory analysis, where students who passed had substantially higher average mock scores.

Previous Failures had a negative coefficient, consistent with the higher average number of previous failures among students who failed.

These coefficients represent **associations learned from the synthetic dataset and should not be interpreted as causal relationships**.

---

## Project Structure

```text
WAEC_Likelihood_Prediction/
│
├── notebooks/
│   └── WAEC_Likelihood_Prediction.ipynb
│
├── data/
│   └── waec_student_dataset.csv
│
├── images/
│   ├── waec_pass_distribution.png
│   ├── study_hours_vs_pass.png
│   ├── attendance_vs_pass.png
│   └── confusion_matrix.png
│
├── README.md
└── requirements.txt
```

---

## Technologies Used

* **Python**
* **Pandas**
* **NumPy**
* **Matplotlib**
* **Scikit-learn**
* **Jupyter Notebook**

### Machine Learning Techniques

* Data Cleaning
* Exploratory Data Analysis
* One-Hot Encoding
* Feature Standardisation
* Train-Test Split
* Logistic Regression
* Classification Metrics
* Confusion Matrix
* ROC-AUC
* Probability Prediction
* Model Coefficient Interpretation

---

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/Kazebakare/WAEC_Likelihood_Prediction.git
```

### 2. Navigate into the project directory

```bash
cd WAEC_Likelihood_Prediction
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
notebooks/WAEC_Likelihood_Prediction.ipynb
```

Run the notebook cells sequentially to reproduce the analysis.

---

## Recommendations

The findings suggest that schools could monitor factors such as:

* Attendance
* Study habits
* Mock examination performance
* Continuous assessment scores
* Previous academic performance

Students identified as potentially at risk could receive additional lessons, academic counselling, revision support, or closer progress monitoring.

Any real-world early-warning system should be used to **support students rather than label or punish them**.

---

## Limitations

The main limitation is that the dataset is **synthetic**. Therefore, the model's performance cannot be assumed to represent performance on real Nigerian WAEC data.

Other limitations include:

* The project focuses primarily on Logistic Regression.
* The available variables do not represent every factor affecting academic performance.
* The model identifies associations rather than causal relationships.
* The predicted probabilities have not been independently calibrated.
* Real-world deployment would require validation using real, anonymised data.

---

## Future Improvements

Future versions of the project could:

* Use real and anonymised student data.
* Compare Logistic Regression with Random Forest and XGBoost.
* Apply cross-validation and hyperparameter tuning.
* Perform probability calibration.
* Develop an interactive early-warning dashboard.
* Include additional educational and socioeconomic variables.
* Test the model across different schools and examination years.
* Evaluate fairness and potential bias.

---

## Conclusion

This project demonstrates a complete machine-learning workflow for investigating WAEC Pass likelihood among Nigerian secondary school students.

The Logistic Regression model achieved **85.5% accuracy** and a **ROC-AUC of 0.914** on the test dataset. More importantly, the model can generate individual Pass probability estimates, providing a foundation for a potential data-driven early-warning approach.

Although the dataset is synthetic, the project demonstrates how educational data can be explored, prepared, modelled, evaluated, and interpreted using Python and machine learning.

> **Problem Definition → Data Understanding → Data Cleaning → Exploratory Data Analysis → Feature Engineering → Model Development → Evaluation → Interpretation → Recommendations**

---

## Author

**Bakare Kazeem Dikirullahi**

Data Science | Machine Learning | Mathematics Education

GitHub: [@Kazebakare](https://github.com/Kazebakare)

---

## Disclaimer

This project is an educational Data Science/Machine Learning capstone project. The dataset is synthetic and does not represent actual WAEC student records. The model should therefore not be used to make real educational decisions without proper validation using reliable, anonymised real-world data.
