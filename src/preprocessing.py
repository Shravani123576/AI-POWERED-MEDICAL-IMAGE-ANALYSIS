from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Image size
IMG_SIZE = 256

# Batch size
BATCH_SIZE = 32

# Training Data Generator
train_datagen = ImageDataGenerator(

    # Normalize pixel values
    rescale=1./255,

    # Augmentation
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True

)

# Validation/Test Generator
test_datagen = ImageDataGenerator(
    rescale=1./255
)

# Load training dataset
train_data = train_datagen.flow_from_directory(

    "data/chest_xray/train",

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    color_mode="grayscale",

    class_mode="binary"

)

# Load validation dataset
val_data = test_datagen.flow_from_directory(

    "data/chest_xray/val",

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    color_mode="grayscale",

    class_mode="binary"

)

# Load test dataset
test_data = test_datagen.flow_from_directory(
    "data/chest_xray/test",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    class_mode="binary",
    shuffle=False
)

# Print class labels
print("Class Labels:", train_data.class_indices)

# Print dataset info
print("Training Samples:", train_data.samples)
print("Validation Samples:", val_data.samples)
print("Testing Samples:", test_data.samples)