import torch
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from torch import nn
import torch.nn.functional as F
import os
from sklearn.metrics import mean_squared_error

# ------------------ Model Definition ------------------ #
class VehicleControlModel(nn.Module):
    def __init__(self):
        super(VehicleControlModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding='same')
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding='same')
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding='same')
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 28 * 28, 256)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(2, 64)
        self.fc3 = nn.Linear(64, 32)
        self._calculate_cnn_output_size()
        self.fc4 = nn.Linear(self.cnn_output_size + 32, 128)

        self.steering_output = nn.Linear(128, 1)
        self.throttle_output = nn.Linear(128, 1)
        self.brake_output = nn.Linear(128, 1)

    def _calculate_cnn_output_size(self):
        dummy_input = torch.zeros(1, 3, 224, 224)
        dummy_output = self._forward_cnn(dummy_input)
        self.cnn_output_size = dummy_output.numel()

    def _forward_cnn(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        x = x.view(x.size(0), -1)
        return x

    def forward(self, image, waypoint):
        x = self._forward_cnn(image)
        y = F.relu(self.fc2(waypoint))
        y = F.relu(self.fc3(y))
        z = torch.cat((x, y), dim=1)
        z = F.relu(self.fc4(z))

        steering = self.steering_output(z)
        throttle = torch.sigmoid(self.throttle_output(z))
        brake = torch.sigmoid(self.brake_output(z))

        return steering, throttle, brake

# ------------------ Utilities ------------------ #
def load_and_preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Error: Failed to read image at {image_path}")
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = img.transpose(2, 0, 1)
    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
    return img

# ------------------ Main Code ------------------ #
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = VehicleControlModel().to(device)
model.load_state_dict(torch.load('Model_V2.pth'))
model.eval()

# Load the Excel data
df = pd.read_excel('Final_Data.xlsx')

# Filter for first 118 images named "0000" to "0117"
df['Base_Name'] = df['Image_Path'].apply(lambda x: os.path.splitext(os.path.basename(x))[0])
df['Base_Name'] = df['Image_Path'].apply(lambda x: os.path.splitext(os.path.basename(x))[0])
df = df.sort_values(by='Base_Name')  # Ensure images are in order
df_filtered = df.iloc[321924:322057]  # Select samples from index 118 to 199 (inclusive)


true_steerings = []
pred_steerings = []
true_throttles = []
pred_throttles = []
true_brakes = []
pred_brakes = []

print("Starting prediction")
for idx, row in df_filtered.iterrows():
    image_path = row['Image_Path']
    waypoint = [row['Target_Waypoint_X'], row['Target_Waypoint_Y']]
    true_steering = row['Steering']
    true_throttle = row['Throttle']
    true_brake = row['Brake']

    if not os.path.exists(image_path):
        print(f"Skipping {image_path} (not found)")
        continue

    try:
        image_tensor = load_and_preprocess_image(image_path).to(device)
    except Exception as e:
        print(f"Error with image {image_path}: {e}")
        continue

    waypoint_tensor = torch.tensor(waypoint, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_steering, pred_throttle, pred_brake = model(image_tensor, waypoint_tensor)

    pred_steerings.append(pred_steering.item())
    true_steerings.append(true_steering)
    pred_throttles.append(pred_throttle.item())
    true_throttles.append(true_throttle)
    pred_brakes.append(pred_brake.item())
    true_brakes.append(true_brake)

# ------------------ Metrics ------------------ #
rmse_steering = np.sqrt(mean_squared_error(true_steerings, pred_steerings))
rmse_throttle = np.sqrt(mean_squared_error(true_throttles, pred_throttles))
rmse_brake = np.sqrt(mean_squared_error(true_brakes, pred_brakes))

print(f"\nRMSE - Steering: {rmse_steering:.4f}")
print(f"RMSE - Throttle: {rmse_throttle:.4f}")
print(f"RMSE - Brake: {rmse_brake:.4f}")

# ------------------ Plotting ------------------ #
def plot_comparison(true_vals, pred_vals, label):
    plt.figure(figsize=(12, 5))
    plt.plot(true_vals, label=f'True {label}', marker='o')
    plt.plot(pred_vals, label=f'Predicted {label}', marker='x')
    plt.title(f'True vs Predicted {label}')
    plt.xlabel('Sample Index')
    plt.ylabel(label)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

plot_comparison(true_steerings, pred_steerings, "Steering")
plot_comparison(true_throttles, pred_throttles, "Throttle")
plot_comparison(true_brakes, pred_brakes, "Brake")
