import os

train_normal = len(os.listdir("data/chest_xray/train/NORMAL"))
train_pneumonia = len(os.listdir("data/chest_xray/train/PNEUMONIA"))

print("Normal Images:", train_normal)
print("Pneumonia Images:", train_pneumonia)