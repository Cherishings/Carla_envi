import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet50
from torch.utils.data import DataLoader
from tqdm import tqdm

# Define transformations for MNIST
def get_data_loaders(batch_size=20):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),  # ResNet expects 3 channels
        transforms.Resize((224, 224)),  # Resize to ResNet input size
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
    test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform, download=True)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

# Define ResNet50 model for MNIST
def get_model():
    model = resnet50(pretrained=True)  # Load pre-trained ResNet50
    for param in model.parameters():  # Freeze convolutional layers
        param.requires_grad = False
    model.fc = nn.Linear(2048, 10)  # Modify the final layer for 10 MNIST classes
    return model

# Training function
def train(model, train_loader, criterion, optimizer, device, epochs=5):
    model.to(device)
    model.train()
    print("Starting training...")

    for epoch in range(epochs):
        running_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        print(f"Epoch {epoch+1} completed. Avg Loss: {running_loss / len(train_loader):.4f}")
    
    # Save the trained model
    torch.save(model.state_dict(), "resnet50_mnist.pth")
    print("Model saved as resnet50_mnist.pth")

# Main execution block
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_data_loaders()
    model = get_model().to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)  # Only train the fully connected layer
    
    train(model, train_loader, criterion, optimizer, device)
    
    print("Training complete!")

if __name__ == "__main__":
    main()
