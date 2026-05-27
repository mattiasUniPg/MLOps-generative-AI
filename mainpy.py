"""Example: train simple CNNs with PyTorch and TensorFlow.

This file provides a minimal, runnable example. Replace sample paths and random
data with your real dataset when using.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import tensorflow as tf
import numpy as np
from torch.utils.data import DataLoader, Dataset
from tensorflow.keras import layers, models


class ImageDataset(Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = self.load_image(self.image_paths[idx])
        label = self.labels[idx]
        return image, label

    def load_image(self, path):
        image = tf.io.read_file(path)
        image = tf.image.decode_image(image, channels=3)
        image = tf.image.resize(image, (224, 224))
        image = image / 255.0
        arr = image.numpy()
        return torch.tensor(arr, dtype=torch.float32).permute(2, 0, 1)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 56 * 56, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def create_tf_model(num_classes=10):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


if __name__ == "__main__":
    # Sample image paths and labels (replace with real data)
    image_paths = ['path/to/image1.jpg', 'path/to/image2.jpg']
    labels = [0, 1]

    # PyTorch dataset and dataloader
    dataset = ImageDataset(image_paths, labels)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

    # PyTorch model
    pytorch_model = SimpleCNN(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(pytorch_model.parameters(), lr=0.001)

    # Train PyTorch model (demo loop)
    pytorch_model.train()
    for epoch in range(1):
        for images, labs in dataloader:
            optimizer.zero_grad()
            outputs = pytorch_model(images)
            loss = criterion(outputs, torch.tensor(labs, dtype=torch.long))
            loss.backward()
            optimizer.step()

    # TensorFlow model (demo with random data)
    tf_model = create_tf_model(num_classes=2)
    tf_images = np.random.rand(2, 224, 224, 3).astype(np.float32)
    tf_labels = np.array([0, 1])
    tf_model.fit(tf_images, tf_labels, epochs=1)   