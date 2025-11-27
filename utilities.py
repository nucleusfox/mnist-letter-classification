import torch
import matplotlib.pyplot as plt

def plot_images_with_labels(images_set, indices):
    fig, axes = plt.subplots(1, len(indices), figsize=(10,2))
    for i, img_i in enumerate(indices):
        img, label = images_set[img_i]
        axes[i].imshow(img.squeeze(), cmap='gray')
        axes[i].set_title("Letter " + chr(64 + label) + "|" + chr(96 + label))
        axes[i].axis('off')
    plt.show()
    

def plot_results(train_losses, train_accs, val_losses, val_accs):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, label='Train Loss')
    plt.plot(epochs, val_losses, label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss vs Epoch")
    plt.subplot(1,2,2)
    plt.plot(epochs, train_accs, label='Train Acc')
    plt.plot(epochs, val_accs, label='Val Acc')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy vs Epoch")
    plt.show()
