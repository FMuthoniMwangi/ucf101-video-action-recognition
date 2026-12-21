import os
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from data_loader import UCF101Dataset, CLASSES
from models.sequence_model import CNNRNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 0.001
NUM_FRAMES = 16

os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/checkpoints", exist_ok=True)

def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for videos, labels in loader:
            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(videos)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main():
    print("Using device:", DEVICE)

    full_train_dataset = UCF101Dataset("train", NUM_FRAMES)

    labels = [label for _, label in full_train_dataset.samples]

    train_indices, val_indices = train_test_split(
        range(len(full_train_dataset)),
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_train_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Training videos: {len(train_dataset)}")
    print(f"Validation videos: {len(val_dataset)}")

    model = CNNRNN(
        num_classes=10,
        rnn_type="LSTM",
        pretrained=True,
        freeze_cnn=False
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam([
        {"params": model.cnn.parameters(), "lr": 0.00001},
        {"params": model.rnn.parameters(), "lr": 0.001},
        {"params": model.classifier.parameters(), "lr": 0.001}
    ])

    train_losses = []
    val_losses = []
    val_accuracies = []
    epoch_times = []

    best_accuracy = 0
    start_total = time.time()

    for epoch in range(EPOCHS):
        epoch_start = time.time()
        model.train()

        running_loss = 0
        total = 0

        for videos, labels in train_loader:
            videos = videos.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(videos)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        train_loss = running_loss / total
        val_loss, val_accuracy = evaluate(
            model, val_loader, criterion
        )

        elapsed = time.time() - epoch_start

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        epoch_times.append(elapsed)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | "
            f"Time: {elapsed:.1f}s"
        )

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(
                model.state_dict(),
                "outputs/checkpoints/best_lstm_frames16.pth"
            )

    total_time = time.time() - start_total

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Frozen CNN + LSTM Training")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/plots/lstm_frames16_loss.png")
    plt.close()

    print("\nTraining complete.")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Total training time: {total_time/60:.2f} minutes")
    print(f"Average epoch time: {sum(epoch_times)/len(epoch_times):.2f}s")
    print("Loss plot saved to outputs/plots/lstm_frames16_loss.png")


if __name__ == "__main__":
    main()
