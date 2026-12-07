import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

# 1. Load the sample dataset
iris = load_iris(as_frame=True)
df = iris.frame.copy()
df = df.rename(columns={"target": "species_id"})
df["species"] = df["species_id"].map(dict(enumerate(iris.target_names)))

print("\nDataset preview:")
print(df.head())
print("\nDataset shape:", df.shape)

# 2. Explore the dataset
print("\nData types:")
print(df.dtypes)
print("\nDescriptive statistics:")
print(df.describe())
print("\nSpecies distribution:")
print(df["species"].value_counts())

# 3. Check and handle missing values
# The original Iris dataset has no missing values. To demonstrate an
# imputation workflow, create a working copy with a few artificial gaps.
working = df.drop(columns=["species_id"]).copy()
numeric_columns = iris.feature_names
working.loc[0, numeric_columns[0]] = np.nan
working.loc[1, numeric_columns[1]] = np.nan

print("\nMissing values before imputation:")
print(working.isnull().sum())

imputer = SimpleImputer(strategy="mean")
working[numeric_columns] = imputer.fit_transform(working[numeric_columns])

print("\nMissing values after imputation:")
print(working.isnull().sum())

# 4. Encode the categorical target
label_encoder = LabelEncoder()
working["species_encoded"] = label_encoder.fit_transform(working["species"])
print("\nSpecies encoding:")
print(dict(zip(label_encoder.classes_,
               label_encoder.transform(label_encoder.classes_))))

# 5. Normalize/standardize numerical features
scaler = StandardScaler()
scaled_values = scaler.fit_transform(working[numeric_columns])
scaled_df = pd.DataFrame(
    scaled_values,
    columns=[f"{column}_scaled" for column in numeric_columns]
)

# 6. Select useful features using ANOVA F-test
X = working[numeric_columns]
y = working["species_encoded"]
selector = SelectKBest(score_func=f_classif, k=2)
selector.fit(X, y)
selected_features = X.columns[selector.get_support()].tolist()

print("\nSelected features:", selected_features)
print("\nFeature scores:")
print(pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False))

# 7. Save the processed dataset
processed = pd.concat(
    [scaled_df, working[["species", "species_encoded"]].reset_index(drop=True)],
    axis=1
)
processed.to_csv("iris_preprocessed.csv", index=False)
print("\nSaved processed data to iris_preprocessed.csv")
print("\nProcessed dataset preview:")
print(processed.head())
