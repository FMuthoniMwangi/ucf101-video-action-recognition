import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
from models.sequence_model import CNNRNN
from data_loader import UCF101Dataset, CLASSES
import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 8
NUM_FRAMES = 4

os.makedirs("outputs/plots", exist_ok=True)

# Load official test set
test_dataset = UCF101Dataset("test", NUM_FRAMES)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)

print(f"Official test videos: {len(test_dataset)}")

# Recreate the fine-tuned 4-frame LSTM
model = CNNRNN(
    num_classes=len(CLASSES),
    rnn_type="LSTM",
    pretrained=False,
    freeze_cnn=False
).to(DEVICE)

checkpoint = torch.load(
    "outputs/checkpoints/best_lstm_frames4.pth",
    map_location=DEVICE
)
model.load_state_dict(checkpoint)
model.eval()

criterion = nn.CrossEntropyLoss()
all_labels = []
all_predictions = []
total_loss = 0

with torch.no_grad():
    for videos, labels in test_loader:
        videos = videos.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(videos)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predictions.cpu().numpy())

accuracy = sum(
    p == y for p, y in zip(all_predictions, all_labels)
) / len(all_labels)

average_loss = total_loss / len(test_dataset)

print("\nFINAL OFFICIAL TEST RESULTS")
print(f"Test loss: {average_loss:.4f}")
print(f"Test accuracy: {accuracy * 100:.2f}%")
print(f"Correct predictions: {sum(p == y for p, y in zip(all_predictions, all_labels))}/{len(all_labels)}")

# Classification report
print("\nCLASSIFICATION REPORT")
print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASSES))),
    target_names=CLASSES,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASSES)))
)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("UCF101 Test Set Confusion Matrix - 4-Frame LSTM")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/plots/confusion_matrix.png", dpi=300)
plt.close()

print("\nConfusion matrix saved to outputs/plots/confusion_matrix.png")

# Misclassified examples
print("\nMISCLASSIFIED VIDEOS")
errors = []
for index, (true_label, predicted_label) in enumerate(
    zip(all_labels, all_predictions)
):
    if true_label != predicted_label:
        video_path = test_dataset.samples[index][0]
        errors.append((video_path, CLASSES[true_label], CLASSES[predicted_label]))

for path, actual, predicted in errors:
    print(f"{path} | Actual: {actual} | Predicted: {predicted}")

print(f"\nTotal misclassified: {len(errors)}")
