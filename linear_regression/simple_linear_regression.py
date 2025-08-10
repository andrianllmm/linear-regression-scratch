import numpy as np
from linear_regression.metrics import mean_squared_error


class SimpleLinearRegression:
    w: float
    b: float
    lr: float
    epochs: int
    epsilon: float

    def __init__(self, lr: float = 0.01, epochs: int = 1000, epsilon: float = 1e-6):
        self.w = np.random.randn()
        self.b = 0
        self.lr = lr
        self.epochs = epochs
        self.epsilon = epsilon

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        m = len(x)
        prev_cost = float("inf")

        for epoch in range(self.epochs):
            y_pred = self.predict(x)
            error = y_pred - y

            dw = (1 / m) * np.dot(error, x)
            db = (1 / m) * np.sum(error)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            cost = mean_squared_error(y, y_pred)
            if abs(cost - prev_cost) < self.epsilon and epoch > 10:
                break
            prev_cost = cost

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.w * x + self.b
