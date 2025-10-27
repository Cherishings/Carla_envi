import matplotlib.pyplot as plt
import cv2
def crop_array(images_i):  # images_i must have dimensions (H,W,C) or (H,W)
    """
    Crop rgb images to the desired height and width
    """
    cropped_height = 384  # crops off the bottom part
    cropped_width = 1024  # crops off both sides symmetrically
    assert cropped_height <= images_i.shape[0]
    assert cropped_width <= images_i.shape[1]
    side_crop_amount = (images_i.shape[1] - cropped_width) // 2
    if len(images_i.shape) > 2:  # for rgb, we have 3 channels
        return images_i[0:cropped_height, side_crop_amount:images_i.shape[1] - side_crop_amount, :]
    else:  # for depth and semantics, there is no channel dimension
        return images_i[0:cropped_height, side_crop_amount:images_i.shape[1] - side_crop_amount]



image = crop_array(cv2.imread('0000.jpg'))
plt.imshow(image)
plt.title("Image")
plt.axis("off")
plt.show()