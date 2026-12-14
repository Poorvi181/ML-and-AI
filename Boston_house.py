import numpy as np
import pandas as pd
import seaborn as sns
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep = "*\s* +", skiprows = 22, header = None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]
feature_names = [
    "CRIM",
    "ZN",
    "INDUS",
    "CHAS",
    "NOX",
    "RM",
    "AGE",
    "DIS",
    "RAD",
    "TAX",
    "PTRATIO",
    "B",
    "LSTAT",
]
boston = pd.DataFrame(data, columns = feature_names)
print(boston.head())
boston["MEDV"] = target
X = boston[["LSTAT", "RM"]]
Y = boston["MEDV"]
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 5)

from sklearn.linear_model import LinearRegression
lin_model = LinearRegression()
lin_model.fit(X_train, Y_train)
from sklearn.metrics import mean_squared_error
Y_test_predict = lin_model.predict(X_test)
rmse_lin_model = np.sqrt(mean_squared_error(Y_test, Y_test_predict))
print("The RMSE in case of multivariable regression is ", rmse_lin_model)
from sklearn.preprocessing import PolynomialFeatures
poly_feature = PolynomialFeatures(degree=2)
X_train_poly = poly_feature.fit_transform(X_train)
poly_model = LinearRegression()
poly_model.fit(X_train_poly, Y_train)