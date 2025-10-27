import cv2
import numpy as np
import matplotlib.pyplot as plt

# Define class mapping
CLASS_MAP = {
    1: 1,   # Road
    14: 2,  # Cars
    24: 3,   # Road Lane Marks
    21: 3, # Obstacles
    12: 4, # Pedestrians
    6: 5 # Traffic lights
}
BACKGROUND_LABEL = 0  # Everything else becomes background

def remap_mask(mask, class_map, background_label=0):
    """Remaps mask pixel values based on class_map."""
    remapped_mask = np.full_like(mask, background_label)  # Initialize all as background
    for old_class, new_class in class_map.items():
        remapped_mask[mask == old_class] = new_class  # Assign new class ID
    return remapped_mask

# Load the original semantic mask
mask_path = "0036.png"  # Update with your file path
mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)  # Load in grayscale

# Apply class remapping
remapped_mask = remap_mask(mask, CLASS_MAP, BACKGROUND_LABEL)

# Display the original and remapped mask
fig, axs = plt.subplots(1, 2, figsize=(12, 6))
axs[0].imshow(mask, cmap="jet")
axs[0].set_title("Original Semantic Mask")
axs[0].axis("off")

axs[1].imshow(remapped_mask, cmap="jet")
axs[1].set_title("Remapped Mask (Filtered Classes)")
axs[1].axis("off")

plt.show()

# Print unique class values in the new mask
unique_classes = np.unique(remapped_mask)
print(f"Unique Class Values in the Remapped Mask: {unique_classes}")
