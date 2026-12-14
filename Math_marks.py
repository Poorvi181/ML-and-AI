import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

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

plt.title("Study Time vs Final Grade")
plt.xlabel("Weekly Study Time")
plt.ylabel("Final Grade")
plt.show()
plt.figure(figsize=(8,5))
sns.scatterplot(data=data, x="absences", y="G3")
plt.title("Absences vs Final Grade")
plt.xlabel("Number of Absences")
plt.ylabel("Final Grade")
plt.show()
plt.figure(figsize=(10, 7))
correlation = data[["studytime", "failures", "absences","G1", "G2", "G3"]].corr()
sns.heatmap(correlation, annot=True, cmap="coolwarm", linewidth=0.5)
plt.title("Student Performance Correlation Heatmap")
plt.show()
X = data [["studytime"]]
Y = data["G3"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)

simple_model = LinearRegression()
simple_model.fit(X_train, Y_train)
simple_predictions = simple_model.predict(X_test)
print("\n========== SIMPLE LINEAR REGRESSION ==========")
print("Slope:", simple_model.coef_[0])
print("Intercept:", simple_model.intercept_)
print("MSE:", mean_squared_error(Y_test, simple_predictions))
print("RMSE:", np.sqrt(mean_squared_error(Y_test, simple_predictions)))
print("MAE:", mean_absolute_error(Y_test, simple_predictions))
print("R2 Score:", r2_score(Y_test, simple_predictions))

plt.figure(figsize=(8,5))
plt.scatter(X_test["studytime"], Y_test, label="Actual Grades")
X_line = np.linspace(data["studytime"].min(), data["studytime"].max(), 100)
Y_line = simple_model.predict(pd.DataFrame({"studytime": X_line}))
plt.plot(X_line, Y_line, color = "red", label = "Regression Line")
plt.xlabel("Study Time")
plt.ylabel("Final Grade")
plt.title("Simple Linear Regression")

plt.legend()
plt.grid()

plt.show()

X = data[["studytime", "failures", "absences", "G1", "G2"]]
Y = data["G3"]

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 42)

model = LinearRegression()
model.fit(X_train, Y_train)
predictions = model.predict(X_test)

print("\n========== MULTIPLE LINEAR REGRESSION ==========")
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("MSE:", mean_squared_error(Y_test, predictions))
print("RMSE:", np.sqrt(mean_squared_error(Y_test, predictions)))
print("MAE:", mean_absolute_error(Y_test, predictions))
print("R2 Score:", r2_score(Y_test, predictions))
plt.figure(figsize=(8, 5))
plt.scatter(Y_test, predictions)
plt.plot([0,20], [0,20], color = "red", linestyle = "--", label = "Perfect Prediction")
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Actualy vs Predicted Student Grades")
plt.legend()
plt.grid()
plt.show()
residuals = Y_test - predictions
plt.figure(figsize=(8,5))
plt.scatter(predictions, residuals)
plt.axhline(y=0, color = "red", linestyle = "--")
plt.xlabel("Predicted Grades")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.grid()
plt.show()
new_student = pd.DataFrame({"studytime:", "failures:", "absences:", "G1:", "G2:" })
predicted_grade = model.predict(new_student)
print("\n========== NEW STUDENT PREDICTION ==========")
print("Predited Final Mathematics Grade:", predicted_grade[0])
