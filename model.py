# Linear Regression with Feature Scaling

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[['Size']]
y = data['Price']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X_scaled, y)

# Predict
predictions = model.predict(X_scaled)

# Accuracy
accuracy = r2_score(y, predictions)

print("Model Accuracy after scaling:", accuracy)


