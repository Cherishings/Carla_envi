import torch
import segmentation_models_pytorch as smp

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load U-Net model with ResNet34 encoder
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=4
).to(device)

# Dummy input (batch size 1, RGB image, 256x256)
dummy_input = torch.randn(1, 3, 256, 256).to(device)

# Get encoder features
with torch.no_grad():
    features = model.encoder(dummy_input)

# Get the final encoder output (deepest feature map)
final_feature = features[-1]
print("Final encoder output shape:", final_feature.shape)
