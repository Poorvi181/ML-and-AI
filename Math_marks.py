import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_errir, mean_absolute_error, r2_score

data = pd.read_csv("student-mat.csv", sep=";")

print("\nFIRST FIVE ROWS")
print(data.head())

print("\nDATASET INFORMATION")
print(data.info())

print("\nDATASET SHAPE")
print(data.shape)

print("\nSTATISTICAL INOFRMATION")
print(data.describe())

print("\nMISSING VALUES")
print(data.isnull().sum())

data = data.dropna()

plt.figure(figsize=(8,5))
sns.histplot(data["G3"], BINS=15, KDE=True)
plt.title("Distrubution of Final Mathematics Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(data=data, x="studytime", y="G3")


