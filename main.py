import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import joblib

# Generate sample data
np.random.seed(42)  # For reproducibility
experience = np.random.randint(1, 20, 100)
salary = 30000 + 2000 * experience + np.random.normal(0, 5000, 100)

df = pd.DataFrame({'Experience': experience, 'Salary': salary})

# Train model
X = df[['Experience']]
y = df['Salary']
model = LinearRegression()
model.fit(X, y)

# Save the model
joblib.dump(model, 'model.pkl')

# Predict for new experience
new_exp = 5
pred = model.predict([[new_exp]])
print(f"Predicted salary for {new_exp} years experience: ${pred[0]:.2f}")

# Plot (commented out for faster execution)
# plt.scatter(df['Experience'], df['Salary'], label='Data')
# plt.plot(df['Experience'], model.predict(X), color='red', label='Regression Line')
# plt.xlabel('Years of Experience')
# plt.ylabel('Salary')
# plt.title('Salary Prediction based on Experience')
# plt.legend()
# plt.savefig('salary_prediction.png')