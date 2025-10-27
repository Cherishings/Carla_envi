import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet50
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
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

# Load trained model
def load_model(model, model_path="resnet50_mnist.pth"):
    model.load_state_dict(torch.load(model_path))
    model.eval()  # Set the model to evaluation mode
    print(f"Model loaded from {model_path}")
    return model

# Evaluate the model (validation and prediction)
def evaluate(model, test_loader, device):
    model.to(device)
    model.eval()  # Ensure the model is in evaluation mode
    correct = 0
    total = 0
    
    # We will store images, predicted labels, and true labels to display later
    images_list = []
    predicted_labels = []
    true_labels = []
    
    with torch.no_grad():  # No need to track gradients during inference
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            
            # Get the predicted class with the highest score
            _, predicted = torch.max(outputs, 1)
            
            # Store the images, predictions, and true labels
            images_list.extend(images.cpu().numpy())  # Store image data (convert to CPU)
            predicted_labels.extend(predicted.cpu().numpy())  # Store predicted labels
            true_labels.extend(labels.cpu().numpy())  # Store true labels
            
            # Count correct predictions
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f"Accuracy on the test dataset: {accuracy:.2f}%")
    
    # Display some images with their predicted and true labels
    show_predictions(images_list[:5], predicted_labels[:5], true_labels[:5])

# Function to show predictions
def show_predictions(images, predicted_labels, true_labels):
    # Convert tensor images to numpy for visualization
    for i in range(len(images)):
        image = images[i]
        image = image.transpose(1, 2, 0)  # Convert from CHW to HWC for plt.imshow()
        image = (image - image.min()) / (image.max() - image.min())  # Normalize the image to 0-1 for display
        
        plt.imshow(image)
        plt.title(f"Pred: {predicted_labels[i]}, True: {true_labels[i]}")
        plt.axis('off')
        plt.show()

# Main execution block
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_data_loaders()
    model = get_model().to(device)
    
    # Load the trained model
    model = load_model(model, "resnet50_mnist.pth")
    
    # Evaluate the model on the test dataset and show predictions
    evaluate(model, test_loader, device)

if __name__ == "__main__":
    main()
