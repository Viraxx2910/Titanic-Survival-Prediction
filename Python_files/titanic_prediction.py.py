
import pandas as pd
import os

print("Titanic Survival Prediction Project Started")

# ==========================================
# LOAD DATASET
# ==========================================

# Correct file path
file_path = r"c:\Users\admin\Documents\Titanic_Survival_Prediction\Dataset\titanic_data.csv (2).csv"

# Check if file exists
if os.path.exists(file_path):

    df = pd.read_csv(file_path)

    print("\nDATASET LOADED SUCCESSFULLY")

else:
    print("\nERROR: Dataset file not found")
    exit()

print(df.columns)
print(df.head())

print("\nDATASET SHAPE")
print(df.shape)

print("\nMISSING VALUES")
print(df.isnull().sum())

# ==========================================
# CLEAN COLUMN NAMES
# ==========================================

df.columns = df.columns.str.strip()

# ==========================================
# HANDLE MISSING VALUES
# ==========================================

# Fill Age column
if 'Age' in df.columns:
    df['Age'] = df['Age'].fillna(df['Age'].median())

# Fill Embarked column
if 'Embarked' in df.columns:

    if not df['Embarked'].mode().empty:
        df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop Cabin column if exists
if 'Cabin' in df.columns:
    df = df.drop(columns=['Cabin'])

# ==========================================
# REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates()

# ==========================================
# DROP UNNECESSARY COLUMNS
# ==========================================

columns_to_drop = []

for col in ['Name', 'Ticket', 'PassengerId']:

    if col in df.columns:
        columns_to_drop.append(col)

if columns_to_drop:
    df = df.drop(columns=columns_to_drop)

# ==========================================
# FINAL CHECK
# ==========================================

print("\nFINAL DATASET INFO")
print(df.info())

print("\nFINAL MISSING VALUES")
print(df.isnull().sum())

print("\nFINAL DATASET SHAPE")
print(df.shape)

# ==========================================
# SAVE CLEANED DATASET
# ==========================================

save_path = r"c:\Users\admin\Documents\Titanic_Survival_Prediction\Dataset\titanic_cleaned.csv"

df.to_csv(save_path, index=False)

print("\nCLEANED DATASET SAVED SUCCESSFULLY")
print("\nSaved at:")
print(save_path)

import matplotlib.pyplot as plt
import seaborn as sns

# Create Screenshots folder automatically
screenshots_path = r"C:\Users\admin\Documents\Titanic_Survival_Prediction\Screenshots"

os.makedirs(screenshots_path, exist_ok=True)

# ==========================================
# SURVIVAL COUNT
# ==========================================

plt.figure(figsize=(6,5))

sns.countplot(x='Survived', data=df)

plt.title("Survival Count")

plt.xlabel("Survived (0 = No, 1 = Yes)")

plt.ylabel("Number of Passengers")

plt.savefig(f"{screenshots_path}\\survival_count.png")

plt.show()

# ==========================================
# SURVIVAL BY GENDER
# ==========================================

print(df[['Sex', 'Survived']].head())

plt.figure(figsize=(6,5))

sns.countplot(
    data=df,
    x='Sex',
    hue='Survived'
)

plt.title("Survival by Gender")

plt.xlabel("Gender")

plt.ylabel("Passenger Count")

plt.savefig(f"{screenshots_path}\\survival_by_gender.png")

plt.show()

# ==========================================
# PASSENGER CLASS DISTRIBUTION
# ==========================================

plt.figure(figsize=(6,5))

sns.countplot(x='Pclass', data=df)

plt.title("Passenger Class Distribution")

plt.xlabel("Passenger Class")

plt.ylabel("Count")

plt.savefig(f"{screenshots_path}\\passenger_class_distribution.png")

plt.show()

# ==========================================
# SURVIVAL BY PASSENGER CLASS
# ==========================================

plt.figure(figsize=(6,5))

sns.countplot(x='Pclass', hue='Survived', data=df)

plt.title("Survival by Passenger Class")

plt.xlabel("Passenger Class")

plt.ylabel("Count")

plt.savefig(f"{screenshots_path}\\survival_by_class.png")

plt.show()

# ==========================================
# AGE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8,5))

sns.histplot(df['Age'], bins=30, kde=True)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Frequency")

plt.savefig(f"{screenshots_path}\\age_distribution.png")

plt.show()

# ==========================================
# FARE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8,5))

sns.histplot(df['Fare'], bins=30, kde=True)

plt.title("Fare Distribution")

plt.xlabel("Fare")

plt.ylabel("Frequency")

plt.savefig(f"{screenshots_path}\\fare_distribution.png")

plt.show()

# ==========================================
# CORRELATION HEATMAP
# ==========================================
# ==========================================
# CORRELATION HEATMAP
# ==========================================

# Convert categorical columns
df_encoded = df.copy()

if 'Sex' in df_encoded.columns:
    df_encoded['Sex'] = df_encoded['Sex'].map({'male': 0, 'female': 1})

if 'Embarked' in df_encoded.columns:
    df_encoded['Embarked'] = df_encoded['Embarked'].astype('category').cat.codes

# Correlation Matrix
corr_matrix = df_encoded.corr(numeric_only=True)

plt.figure(figsize=(12, 8))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdYlBu_r",
    linewidths=1,
    linecolor="white",
    square=True,
    vmin=-1,
    vmax=1,
    center=0,
    cbar_kws={
        "label": "Correlation Coefficient",
        "shrink": 0.85
    },
    annot_kws={
        "size": 10,
        "weight": "bold"
    }
)

plt.title(
    "Titanic Dataset Correlation Heatmap",
    fontsize=18,
    fontweight="bold",
    pad=20
)

plt.xticks(rotation=45, ha='right', fontsize=10)
plt.yticks(rotation=0, fontsize=10)

plt.tight_layout()

plt.savefig(
    f"{screenshots_path}\\correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# ==========================================
# EDA COMPLETED
# ==========================================

print("\nEDA COMPLETED SUCCESSFULLY")

print("\nCharts saved inside Screenshots folder")


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# PREPARE FEATURES & TARGET
# ==========================================

# Features (Input)
X = df.drop('Survived', axis=1)

# Target (Output)
y = df['Survived']

print("\nFEATURES:")
print(X.columns)

# ==========================================
# CONVERT CATEGORICAL DATA
# ==========================================

# Convert Sex column
if 'Sex' in X.columns:

    X['Sex'] = X['Sex'].map({
        'male': 0,
        'female': 1
    })

# Convert Embarked column
if 'Embarked' in X.columns:

    X['Embarked'] = X['Embarked'].map({
        'S': 0,
        'C': 1,
        'Q': 2
    })

# Fill remaining missing values
X = X.fillna(X.median(numeric_only=True))

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN TEST SPLIT COMPLETED")

print("\nTraining Data Shape:")
print(X_train.shape)

print("\nTesting Data Shape:")
print(X_test.shape)

# ==========================================
# MODEL BUILDING
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("\nMODEL TRAINED SUCCESSFULLY")

# ==========================================
# PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)

print("\nPREDICTIONS COMPLETED")

# ==========================================
# ACCURACY SCORE
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(round(accuracy * 100, 2), "%")

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nCONFUSION MATRIX:")
print(cm)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(y_test, y_pred)

print("\nCLASSIFICATION REPORT:")
print(report)

# ==========================================
# IMPORT LIBRARIES
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ==========================================
# CREATE SCREENSHOTS FOLDER
# ==========================================

import os

screenshots_path = r"C:\Users\admin\Documents\Titanic_Survival_Prediction\Screenshots"

os.makedirs(screenshots_path, exist_ok=True)

# ==========================================
# 1. CONFUSION MATRIX HEATMAP
# ==========================================

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix Heatmap")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.savefig(f"{screenshots_path}\\confusion_matrix_heatmap.png")

plt.show()

# ==========================================
# 2. SURVIVAL PREDICTION COUNT
# ==========================================

plt.figure(figsize=(6,5))

sns.countplot(x=y_pred)

plt.title("Predicted Survival Count")

plt.xlabel("Prediction")

plt.ylabel("Passenger Count")

plt.savefig(f"{screenshots_path}\\prediction_count.png")

plt.show()

# ==========================================
# 3. FEATURE IMPORTANCE GRAPH
# ==========================================

feature_importance = pd.DataFrame({

    'Feature': X.columns,

    'Importance': abs(model.coef_[0])

})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(8,5))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_importance
)

plt.title("Feature Importance")

plt.savefig(f"{screenshots_path}\\feature_importance.png")

plt.show()

# ==========================================
# 4. ACTUAL VS PREDICTED
# ==========================================

comparison_df = pd.DataFrame({

    'Actual': y_test.values,

    'Predicted': y_pred

})

plt.figure(figsize=(6,5))

sns.countplot(
    x='Actual',
    hue='Predicted',
    data=comparison_df
)

plt.title("Actual vs Predicted Survival")

plt.savefig(f"{screenshots_path}\\actual_vs_predicted.png")

plt.show()

# ==========================================
# STAGE 6 COMPLETED
# ==========================================

print("\nSTAGE 6 COMPLETED SUCCESSFULLY")

print("\nCharts saved inside Screenshots folder")

# ==========================================
# IMPORT PICKLE
# ==========================================

import pickle

# ==========================================
# CREATE MODEL FOLDER
# ==========================================

model_path = r"c:\Users\admin\Documents\Titanic_Survival_Prediction\Models"

import os

os.makedirs(model_path, exist_ok=True)

# ==========================================
# SAVE MODEL
# ==========================================

pickle.dump(
    model,
    open(f"{model_path}\\titanic_model.pkl", 'wb')
)

print("\nMODEL SAVED SUCCESSFULLY")

# ==========================================
# LOAD SAVED MODEL
# ==========================================

loaded_model = pickle.load(
    open(f"{model_path}\\titanic_model.pkl", 'rb')
)

print("\nMODEL LOADED SUCCESSFULLY")

# ==========================================
# CUSTOM PASSENGER PREDICTION
# ==========================================

# Passenger Data:
# [Pclass, Sex, Age, SibSp, Parch, Fare, Embarked]

custom_passenger = [[
    1,      # Pclass
    1,      # Sex (female=1)
    25,     # Age
    0,      # SibSp
    0,      # Parch
    100,    # Fare
    1       # Embarked (C=1)
]]

prediction = loaded_model.predict(custom_passenger)

# ==========================================
# RESULT
# ==========================================

print("\nCUSTOM PASSENGER PREDICTION:")

if prediction[0] == 1:

    print("Passenger would SURVIVE")

else:

    print("Passenger would NOT SURVIVE")

