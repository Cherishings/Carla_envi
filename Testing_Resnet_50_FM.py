import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image

# Load the pre-trained ResNet-50 model
resnet50 = models.resnet50(pretrained=True)

# Remove the fully connected layer (classifier) at the end
resnet50 = torch.nn.Sequential(*(list(resnet50.children())[:-2])) # Remove avgpool and fc

# Set the model to evaluation mode
resnet50.eval()

# Image transformations
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load an image
image_path = "0000.jpg" # Replace with your image path
image = Image.open(image_path)
image_tensor = transform(image).unsqueeze(0) # Add batch dimension

# Get the feature map
with torch.no_grad():
    feature_map = resnet50(image_tensor)

# Print the dimensionality of the feature map
print("Feature map dimensionality:", feature_map.shape)

# Display the feature maps (example: showing the first few channels)
import matplotlib.pyplot as plt
import numpy as np

num_channels_to_display = min(64, feature_map.shape[1])  # Display up to 64 channels

plt.figure(figsize=(10, 10))
for i in range(num_channels_to_display):
    plt.subplot(8, 8, i + 1)
    plt.imshow(feature_map[0, i, :, :].numpy(), cmap='viridis')
    plt.axis('off')
plt.show()