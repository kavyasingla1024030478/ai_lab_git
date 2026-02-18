# Linear Regression Example

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Step 1: Load dataset
data = pd.read_csv("dataset.csv")

# Step 2: Separate input and output
X = data[['Size']]
y = data['Price']

# Step 3: Create model
model = LinearRegression()

# Step 4: Train model
model.fit(X, y)

# Step 5: Predict
predictions = model.predict(X)

# Step 6: Calculate accuracy
accuracy = r2_score(y, predictions)

# Step 7: Print accuracy
print("Model Accuracy:", accuracy)

