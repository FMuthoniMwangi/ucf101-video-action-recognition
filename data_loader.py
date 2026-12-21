import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

CLASSES = [
    "ApplyEyeMakeup", "Archery", "BabyCrawling", "Basketball",
    "Biking", "Diving", "PlayingGuitar", "Rowing", "Surfing",
    "WalkingWithDog"
]

CLASS_TO_IDX = {name: i for i, name in enumerate(CLASSES)}

DATA_DIR = Path("data/ucf101")
VIDEO_DIR = DATA_DIR / "videos"
ANNOTATION_DIR = DATA_DIR / "ucfTrainTestlist"


class UCF101Dataset(Dataset):
    def __init__(self, split="train", num_frames=8, image_size=224):
        self.num_frames = num_frames
        self.image_size = image_size
        self.samples = []

        filename = "trainlist01.txt" if split == "train" else "testlist01.txt"

        with open(ANNOTATION_DIR / filename) as f:
            for line in f:
                relative_path = line.strip().split()[0]
                class_name = relative_path.split("/")[0]

                if class_name not in CLASS_TO_IDX:
                    continue

                video_name = relative_path.split("/")[-1]
                video_path = VIDEO_DIR / "UCF-101" / class_name / video_name

                if not video_path.exists():
                    raise FileNotFoundError(video_path)

                self.samples.append(
                    (str(video_path), CLASS_TO_IDX[class_name])
                )

        print(f"{split}: loaded {len(self.samples)} videos")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        video_path, label = self.samples[index]

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open video: {video_path}")

        # Read frames sequentially instead of seeking to reported positions.
        valid_frames = []

        while True:
            success, frame = cap.read()

            if not success:
                break

            valid_frames.append(frame)

        cap.release()

        if len(valid_frames) == 0:
            raise RuntimeError(f"No readable frames: {video_path}")

        # Sample evenly from frames actually decoded.
        indices = np.linspace(
            0, len(valid_frames) - 1, self.num_frames
        ).astype(int)

        frames = []

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

        for frame_idx in indices:
            frame = valid_frames[frame_idx]
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(
                frame, (self.image_size, self.image_size)
            )
            frame = frame.astype(np.float32) / 255.0
            frame = (frame - mean) / std
            frames.append(frame)

        frames = np.stack(frames)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)

        return frames, torch.tensor(label, dtype=torch.long)


if __name__ == "__main__":
    train_dataset = UCF101Dataset("train", num_frames=8)
    test_dataset = UCF101Dataset("test", num_frames=8)

    frames, label = train_dataset[0]

    print("Dataset test successful!")
    print("Frame tensor shape:", frames.shape)
    print("Class:", CLASSES[label.item()])
    print("Training videos:", len(train_dataset))
    print("Testing videos:", len(test_dataset))
