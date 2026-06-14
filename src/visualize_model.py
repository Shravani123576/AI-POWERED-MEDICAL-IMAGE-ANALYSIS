from tensorflow.keras.utils import plot_model
from model import model

plot_model(
    model,
    to_file='outputs/model_structure.png',
    show_shapes=True,
    show_layer_names=True
)

print("Model structure saved.")