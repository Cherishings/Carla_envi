import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split
from tqdm import tqdm

class VehicleControlModel(nn.Module):
    def __init__(self):
        super(VehicleControlModel, self).__init__()

        # Image processing CNN layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding='same') # Conv2d(image channels, N_Of_Kernals, kernal size = 5x5, same = output size unchanged)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding='same')
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding='same')
        self.pool3 = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(128 * 28 * 28, 256)
        self.dropout = nn.Dropout(0.2)

        # Fully connected layers for waypoints
        self.fc2 = nn.Linear(2, 64)
        self.fc3 = nn.Linear(64, 32)

        # Calculate the size after the CNN layers dynamically
        self._calculate_cnn_output_size()

        # Final fully connected layer for both image + waypoint features
        self.fc4 = nn.Linear(self.cnn_output_size + 32, 128)

        # Output layers for steering, throttle, brake
        self.steering_output = nn.Linear(128, 1)  # Steering (-1 to 1)
        self.throttle_output = nn.Linear(128, 1)  # Throttle (0 to 1)
        self.brake_output = nn.Linear(128, 1)  # Brake (Binary)

    def _calculate_cnn_output_size(self):
        # Test a dummy input to calculate the CNN output size
        dummy_input = torch.zeros(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1])  # (batch_size, channels, height, width)
        dummy_output = self._forward_cnn(dummy_input)
        self.cnn_output_size = dummy_output.numel()

    def _forward_cnn(self, x):
        # Pass input through the CNN layers
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        x = x.view(x.size(0), -1)  # Flatten the output
        return x

    def forward(self, image, waypoint):
        # Pass image through CNN
        x = self._forward_cnn(image)

        # Pass waypoint through fully connected layers
        y = F.relu(self.fc2(waypoint))
        y = F.relu(self.fc3(y))

        # Concatenate image and waypoint features
        z = torch.cat((x, y), dim=1)
        z = F.relu(self.fc4(z))

        # Output predictions
        steering = self.steering_output(z)  # Steering
        throttle = torch.sigmoid(self.throttle_output(z))  # Throttle
        brake = torch.sigmoid(self.brake_output(z))  # Brake
        
        return steering, throttle, brake
