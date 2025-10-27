import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the semantic mask
mask_path = "0084.png"  # Update with your file path
mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # Load in grayscale

# Get unique class values
unique_classes = np.unique(mask)

# Display the mask
plt.figure(figsize=(6, 6))
plt.imshow(mask, cmap="jet")  # "jet" colormap helps visualize class regions
plt.colorbar(label="Class IDs")
plt.title("Semantic Segmentation Mask")
plt.axis("off")
plt.show()

# Print the unique class values
print(f"Unique Class Values in the Mask: {unique_classes}")
