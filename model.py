# Decision Tree Model Example

import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("dataset.csv")

# Separate input and output
X = data[['Size']]
y = data['Price']

# Create Decision Tree model
model = DecisionTreeRegressor()

# Train model
model.fit(X, y)

# Predict
predictions = model.predict(X)

# Accuracy
accuracy = r2_score(y, predictions)

print("Decision Tree Accuracy:", accuracy)



