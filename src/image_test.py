import cv2
import matplotlib.pyplot as plt

# Image path
image_path = "data/chest_xray/train/PNEUMONIA/person1_bacteria_1.jpeg"

# Read image in grayscale
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

# Display image
plt.imshow(image, cmap='gray')
plt.title("Sample X-Ray Image")
plt.axis("off")

plt.show()