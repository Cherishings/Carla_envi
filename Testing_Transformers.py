import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from transformers import ViTModel

# ==== 1. DATASET LOADING & PREPROCESSING ====
class MNISTSegmentationDataset(Dataset):
    def __init__(self, train=True):
        self.mnist = torchvision.datasets.MNIST(
            root="./data", train=train, download=True,
            transform=transforms.Compose([
                transforms.Resize((224, 224)),  # Resize MNIST to 224x224 for ViT
                transforms.ToTensor()
            ])
        )

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        img, label = self.mnist[idx]
        img = img.repeat(3, 1, 1)  # Convert grayscale to 3-channel

        # Generate segmentation mask (1 = digit, 0 = background)
        mask = (img[0] > 0).float()  

        # Fix: Properly resize the single-channel mask
        mask = transforms.Resize((224, 224))(mask.unsqueeze(0)).squeeze(0)  

        return img, label, mask


# Data loaders
batch_size = 32
train_dataset = MNISTSegmentationDataset(train=True)
test_dataset = MNISTSegmentationDataset(train=False)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# ==== 2. DEFINE THE MULTI-TASK ViT MODEL ====
class MultiTaskViT(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")  # Pretrained ViT
        hidden_dim = 768  # Output dimension of ViT

        # Classification head (predict digit 0-9)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

        # Segmentation head (pixel-wise classification)
        self.segmentation = nn.Sequential(
            nn.ConvTranspose2d(hidden_dim, 64, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 1, kernel_size=2, stride=2),  # Output: 1-channel segmentation map
            nn.Sigmoid()  # Output range [0,1]
        )

    def forward(self, x):
        outputs = self.vit(x)  
        features = outputs.last_hidden_state  # [B, 197, 768]  (ViT outputs 197 tokens per image)

        # Classification (use [CLS] token at index 0)
        class_output = self.classifier(features[:, 0, :])  

        # Segmentation (reshape patch embeddings into feature map)
        seg_features = features[:, 1:, :].permute(0, 2, 1).reshape(-1, 768, 14, 14)
        seg_output = self.segmentation(seg_features)  

        return class_output, seg_output

# ==== 3. TRAINING FUNCTION ====
def train_model(model, train_loader, test_loader, epochs=5, lr=1e-4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion_classification = nn.CrossEntropyLoss()
    criterion_segmentation = nn.BCELoss()

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_train_loss, total_correct = 0, 0

        for images, labels, masks in train_loader:
            images, labels, masks = images.to(device), labels.to(device), masks.to(device)

            optimizer.zero_grad()
            class_pred, seg_pred = model(images)

            loss_class = criterion_classification(class_pred, labels)
            loss_seg = criterion_segmentation(seg_pred.squeeze(1), masks)
            loss = loss_class + 0.5 * loss_seg  
            
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            total_correct += (class_pred.argmax(1) == labels).sum().item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for images, labels, masks in test_loader:
                images, labels, masks = images.to(device), labels.to(device), masks.to(device)
                class_pred, seg_pred = model(images)
                
                loss_class = criterion_classification(class_pred, labels)
                loss_seg = criterion_segmentation(seg_pred.squeeze(1), masks)
                loss = loss_class + 0.5 * loss_seg
                
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(test_loader)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # Plot Loss
    plt.plot(range(1, epochs + 1), train_losses, label="Train Loss")
    plt.plot(range(1, epochs + 1), val_losses, label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training & Validation Loss")
    plt.show()

# ==== 4. MAKE PREDICTIONS & VISUALIZE RESULTS ====
def visualize_predictions(model, test_loader):
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    images, labels, masks = next(iter(test_loader))
    images, labels, masks = images.to(device), labels.to(device), masks.to(device)

    with torch.no_grad():
        class_pred, seg_pred = model(images)

    # Convert predictions to CPU
    images, labels, masks, seg_pred = images.cpu(), labels.cpu(), masks.cpu(), seg_pred.cpu()

    # Plot original images, ground truth masks, and predicted masks
    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for i in range(5):  
        axes[0, i].imshow(images[i][0], cmap="gray")  # Original image
        axes[0, i].set_title(f"Label: {labels[i].item()}")

        axes[1, i].imshow(masks[i], cmap="gray")  # Ground truth segmentation
        axes[1, i].set_title("Ground Truth Mask")

        axes[2, i].imshow(seg_pred[i].squeeze(0), cmap="gray")  # Predicted segmentation
        axes[2, i].set_title("Predicted Mask")

        for ax in axes[:, i]:
            ax.axis("off")

    plt.show()

# ==== 5. TRAIN & TEST MODEL ====
model = MultiTaskViT()
train_model(model, train_loader, test_loader, epochs=5)
visualize_predictions(model, test_loader)
