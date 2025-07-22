import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import numpy as np
from simple_linear_regression import SimpleLinearRegression
from metrics import mean_squared_error


def test_linear_regression_fit_and_predict():
    w = 2
    b = 1
    x = np.arange(10)
    y = w * x + b

    model = SimpleLinearRegression(lr=0.01, epochs=1000)
    model.fit(x, y)

    assert abs(model.w - w) < 0.5
    assert abs(model.b - b) < 0.5

    y_pred = model.predict(x)

    mse = mean_squared_error(y, y_pred)

    assert mse < 1.0
