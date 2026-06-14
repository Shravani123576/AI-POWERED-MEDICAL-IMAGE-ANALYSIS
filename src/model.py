from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

# Create CNN model
model = Sequential([

    # First Convolution Layer
    Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(256,256,1)
    ),

    # First Pooling Layer
    MaxPooling2D(pool_size=(2,2)),

    # Second Convolution Layer
    Conv2D(
        64,
        (3,3),
        activation='relu'
    ),

    # Second Pooling Layer
    MaxPooling2D(pool_size=(2,2)),

    # Convert 2D → 1D
    Flatten(),

    # Dense Layer
    Dense(
        128,
        activation='relu'
    ),

    # Dropout Layer
    Dropout(0.5),

    # Output Layer
    Dense(
        1,
        activation='sigmoid'
    )

])

# Compile Model
model.compile(

    optimizer='adam',

    loss='binary_crossentropy',

    metrics=['accuracy']

)

# Print model summary
model.summary()