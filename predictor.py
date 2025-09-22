import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


data = pd.read_csv("AAPL.csv") 

data['Date'] = pd.to_datetime(data['Date']) 
data = data.dropna(subset=['Date', 'Close'])
data = data.sort_values('Date')

data['Day'] = range(1, len(data) + 1) 

X = data[['Day']]
y = data['Close']

model = LinearRegression()
model.fit(X, y)

future_days = np.arange(len(data)+1, len(data)+6).reshape(-1,1)
preds = model.predict(future_days)

print("Predictions for next 5 days:", preds)

plt.subplot(1,2,1)
plt.scatter(X, y, color="blue", s=2, label="Historical Data") 
plt.plot(future_days, preds, color="red", linewidth=2.5, label="Predicted Prices") 
plt.axvline(x=len(data), color="gray", linestyle="--", linewidth=0.25, label="Prediction Start")
plt.title("Apple Stock Price")
plt.xlabel("Trading Day")
plt.ylabel("Stock Price (USD)")
plt.legend()

plt.subplot(1,2,2)
predicted_days = np.arange(1, 6)
plt.xlim(1,6)
plt.plot(predicted_days, preds, color="red", linewidth=2.5,marker='o',markersize=3.67, label="Predicted Prices")

plt.title("Apple Stock Price Predictions - Next 5 Days (Full View)")
plt.xlabel("Future Day")
plt.ylabel("Predicted Stock Price (USD)")
plt.legend()

plt.show()
