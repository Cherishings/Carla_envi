import os
import cv2
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import segmentation_models_pytorch as smp
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm  # Import tqdm for progress bar
from sklearn.utils import shuffle

# --------------------------------
# 1️⃣ Define Class Mapping
# --------------------------------
CLASS_MAP = {
    1: 1,   # Road
    14: 2,  # Cars
    24: 3   # Lane Marks
}
BACKGROUND_LABEL = 0  # Everything else → Background
NUM_CLASSES = 4  # (Background + Road + Cars + Lane Marks)

def remap_mask(mask, class_map, background_label=0):
    """Remaps mask pixel values based on class_map."""
    remapped_mask = np.full_like(mask, background_label)  # Initialize all as background
    for old_class, new_class in class_map.items():
        remapped_mask[mask == old_class] = new_class  # Assign new class ID
    return remapped_mask

# --------------------------------
# 2️⃣ Load Data from Excel
# --------------------------------
data_path = "Sem_Aug_WP_Training_Data.xlsx"  # Update with your actual file path
df = pd.read_excel(data_path)
df = shuffle(df).reset_index(drop=True)  # Shuffle dataset

# --------------------------------
# 3️⃣ Custom Dataset Class
# --------------------------------
class SegmentationDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.iloc[idx]['Image_Path']
        mask_path = self.df.iloc[idx]['Semantic_Path']

        # Load image and mask
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Remap mask classes
        mask = remap_mask(mask, CLASS_MAP, BACKGROUND_LABEL)

        # Apply transformations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        return image, mask  # Keep as (H, W) without extra channel

# --------------------------------
# 4️⃣ Data Augmentation & DataLoader
# --------------------------------
transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.5,), std=(0.5,)),
    ToTensorV2()
])

dataset = SegmentationDataset(df, transform)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=50, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=10, shuffle=False)

# --------------------------------
# 5️⃣ Load & Modify U-Net Model
# --------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=NUM_CLASSES
).to(device)

# --------------------------------
# 6️⃣ Loss Function & Optimizer
# --------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# --------------------------------
# 7️⃣ Training & Validation Loop
# --------------------------------
def train(model, train_loader, val_loader, criterion, optimizer, epochs=10):
    train_losses = []
    val_losses = []
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for images, masks in progress_bar:
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks.long())
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=f"{epoch_loss / len(train_loader):.4f}")
        
        train_loss = epoch_loss / len(train_loader)
        train_losses.append(train_loss)
        val_loss = validate(model, val_loader, criterion)
        val_losses.append(val_loss)
        
        print(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")
    
    # Save losses to file
    with open("stats.txt", "w") as f:
        for i in range(epochs):
            f.write(f"Epoch {i+1}: Train Loss: {train_losses[i]:.4f}, Validation Loss: {val_losses[i]:.4f}\n")
    
    # Plot losses
    plt.plot(range(1, epochs + 1), train_losses, label='Train Loss')
    plt.plot(range(1, epochs + 1), val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    plt.savefig("loss_plot.png")
    plt.show()

def validate(model, loader, criterion):
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = criterion(outputs, masks.long())
            val_loss += loss.item()
    return val_loss / len(loader)

# Start Training
print("Starting Training")
train(model, train_loader, val_loader, criterion, optimizer, epochs=10)

# --------------------------------
# 8️⃣ Save Model
# --------------------------------
torch.save(model.state_dict(), "unet_segmentation_final.pth")
print("Model saved!")

# --------------------------------
# 9️⃣ Inference (Test on a New Image)
# --------------------------------
def predict(model, image_path):
    model.eval()
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transformed = transform(image=image)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(transformed)
        pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()
    
    plt.imshow(pred_mask, cmap="jet")
    plt.axis("off")
    plt.show()

# Test on an image
predict(model, df.iloc[0]['Image_Path'])
