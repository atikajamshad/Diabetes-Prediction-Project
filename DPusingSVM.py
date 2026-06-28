# ==========================================
# IMPORT LIBRARIES
# ==========================================

import numpy as np  # Numerical operations and array handling
import pandas as pd  # Data loading and manipulation

from sklearn.preprocessing import StandardScaler  # Feature scaling
from sklearn.model_selection import train_test_split  # Train-test split
from sklearn import svm  # Support Vector Machine
from sklearn.metrics import accuracy_score  # Accuracy calculation


# ==========================================
# LOAD DATASET
# ==========================================

# Make sure diabetes.csv is in the same folder
# as this notebook or Python file.

diabetes_dataset = pd.read_csv("diabetes.csv")


# ==========================================
# DATA COLLECTION AND ANALYSIS
# ==========================================

print("First 5 Rows:")
print(diabetes_dataset.head())

print("\nDataset Shape:")
print(diabetes_dataset.shape)

print("\nStatistical Summary:")
print(diabetes_dataset.describe())

print("\nOutcome Distribution:")
print(diabetes_dataset["Outcome"].value_counts())

print("\nAverage Values by Outcome:")
print(diabetes_dataset.groupby("Outcome").mean())


# ==========================================
# DATA PREPROCESSING
# ==========================================

# Features (Inputs)
X = diabetes_dataset.drop(columns=["Outcome"])

# Target (Output)
Y = diabetes_dataset["Outcome"]

print("\nFeatures:")
print(X)

print("\nTarget:")
print(Y)


# ==========================================
# DATA STANDARDIZATION
# ==========================================

# Create scaler
scaler = StandardScaler()

# Learn mean and standard deviation
scaler.fit(X)

# Scale all features
standardized_data = scaler.transform(X)

# Replace original features
X = standardized_data

print("\nStandardized Features:")
print(X)


# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,      # 20% test data
    stratify=Y,         # Maintain class balance
    random_state=2      # Reproducible results
)

print("\nShapes:")
print("Original X:", X.shape)
print("Training X:", X_train.shape)
print("Testing X:", X_test.shape)


# ==========================================
# MODEL TRAINING
# ==========================================

# Create Support Vector Machine model
classifier = svm.SVC(kernel="linear")

# Train model
classifier.fit(X_train, Y_train)


# ==========================================
# MODEL EVALUATION - TRAINING DATA
# ==========================================

X_train_prediction = classifier.predict(X_train)

training_data_accuracy = accuracy_score(
    Y_train,
    X_train_prediction
)

print("\nAccuracy Score of Training Data:")
print(training_data_accuracy)


# ==========================================
# MODEL EVALUATION - TEST DATA
# ==========================================

X_test_prediction = classifier.predict(X_test)

test_data_accuracy = accuracy_score(
    Y_test,
    X_test_prediction
)

print("\nAccuracy Score of Test Data:")
print(test_data_accuracy)


# ==========================================
# MAKING A PREDICTION
# ==========================================

# Example patient data
# Pregnancies
# Glucose
# BloodPressure
# SkinThickness
# Insulin
# BMI
# DiabetesPedigreeFunction
# Age

input_data = (
    5,
    166,
    72,
    19,
    175,
    25.8,
    0.587,
    51
)

# Convert tuple to NumPy array
input_data_as_numpy_array = np.asarray(input_data)

# Reshape because model expects a 2D array
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

# Apply the same scaling used during training
std_data = scaler.transform(input_data_reshaped)

print("\nStandardized Input:")
print(std_data)

# Make prediction
prediction = classifier.predict(std_data)

print("\nPrediction:")
print(prediction)

if prediction[0] == 0:
    print("The person is NOT diabetic")
else:
    print("The person IS diabetic")
