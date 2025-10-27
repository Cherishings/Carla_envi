import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

# Load the Excel file
file_path = 'Steering_Aug.xlsx'
df = pd.read_excel(file_path)

# Rescale the 'Steering' data to be between -1 and 1 while preserving the distribution
scaler = MinMaxScaler(feature_range=(-1, 1))
df['Steering'] = scaler.fit_transform(df[['Steering']])

# Manually specify the columns to plot
columns_to_plot = ['Steering']  # You can add 'Throttle', 'Brake' if you want

# Loop and plot histograms
for col in columns_to_plot:
    if col in df.columns:
        plt.figure(figsize=(8, 4))
        df[col].dropna().astype(float).hist(bins=50, edgecolor='black')  # Convert to float if needed
        plt.title(f'Histogram of {col} After')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    else:
        print(f"Column '{col}' not found in DataFrame.")
