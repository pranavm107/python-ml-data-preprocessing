# Python Machine Learning & Data Preprocessing

A practical implementation of data preprocessing techniques using Python and the Iris Flower dataset.

## Overview

Data preprocessing is an essential stage in the machine learning pipeline. It involves transforming raw data into a clean, structured, and suitable format for machine learning algorithms.

This project demonstrates a complete preprocessing workflow using Python, NumPy, Pandas, and Scikit-learn.

## Objectives

- Explore and understand dataset structures.
- Identify and handle missing values.
- Perform categorical data encoding.
- Apply feature scaling and standardization.
- Select relevant features for machine learning.
- Export processed datasets for further analysis.

## Technology Stack

- **Language:** Python
- **Numerical Computing:** NumPy
- **Data Analysis:** Pandas
- **Machine Learning:** Scikit-learn

## Dataset

**Iris Flower Dataset**

The dataset contains 150 observations across three flower species:

- Setosa
- Versicolor
- Virginica

Features:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

The dataset is loaded directly using Scikit-learn.

## Project Structure

```text
python-ml-data-preprocessing/
│
├── preprocess_iris.py
├── iris_preprocessed.csv
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

## Preprocessing Workflow

### 1. Data Loading

Load the Iris dataset and convert it into a Pandas DataFrame.

### 2. Exploratory Data Analysis

Inspect dataset dimensions, data types, descriptive statistics, and class distributions.

### 3. Missing Value Handling

Identify missing values and demonstrate mean-based imputation using SimpleImputer.

Note: Artificial missing entries are introduced into a working copy because the original Iris dataset contains no missing values.

### 4. Categorical Encoding

Convert categorical species labels into numerical representations using LabelEncoder.

### 5. Feature Scaling

Apply StandardScaler to standardize numerical features.

### 6. Feature Selection

Use SelectKBest with the ANOVA F-test to identify informative features.

### 7. Data Export

Export the processed dataset into a CSV file for further machine learning applications.

## Installation and Execution

Clone the repository:

```bash
git clone https://github.com/pranavm107/python-ml-data-preprocessing.git
cd python-ml-data-preprocessing
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Execute the project:

```bash
python preprocess_iris.py
```

The processed dataset will be generated as `iris_preprocessed.csv`.

## Learning Outcomes

- Understanding Python libraries used in machine learning.
- Practical experience with data manipulation.
- Knowledge of data cleaning and transformation.
- Understanding feature scaling and selection.
- Building a reproducible preprocessing pipeline.

## Future Improvements

- Data visualization using Matplotlib and Seaborn.
- Train-test splitting.
- Machine learning model implementation.
- Model evaluation and performance comparison.
- Experimentation with additional datasets.

## Author

**Pranav Agneesh M**

GitHub: [@pranavm107](https://github.com/pranavm107)

LinkedIn: [Pranav Agneesh](https://www.linkedin.com/in/pranav-agneesh)

---

If you find this project useful, consider giving the repository a star.
