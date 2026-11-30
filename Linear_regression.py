import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

x = np.array([[1], [2], [3], [4], [5], [6]])
y = np.array([30, 40, 50, 60, 70, 80])

model = LinearRegression()

model.fit(x, y )

m = model.coef_[0]
c = model.intercept_

print("Slope(m):", m)
print("Intercept(c):", c)

predictions = model.predict(x)

print("Predicted values:", predictions)

mse = mean_squared_error(y, predictions)

rmse = np.sqrt(mse)

print("MSE:", mse)
print("RMSE:", rmse)

new_prediction = model.predict([[7]])

print("Predicted score for 7 hours:", new_prediction[0])

plt.scatter(x, y, label = "Actual Data")
plt.plot(x, predictions, label = "Line of Best Fit")

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Linear Regression")

plt.legend()
plt.show()
