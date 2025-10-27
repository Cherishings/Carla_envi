import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt

# --------------------------------
# Load Model
# --------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=4
).to(device)
model.load_state_dict(torch.load("unet_segmentation.pth", map_location=device))
model.eval()

# --------------------------------
# Define Transformations
# --------------------------------
transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.5,), std=(0.5,)),
    ToTensorV2()
])

# --------------------------------
# Prediction Function
# --------------------------------
def predict(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transformed = transform(image=image)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(transformed)
        pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()
    
    plt.imshow(pred_mask, cmap="jet")
    plt.axis("off")
    plt.show()

# Example Usage
image_path = "0054.jpg"  # Replace with your image path
predict(image_path)
