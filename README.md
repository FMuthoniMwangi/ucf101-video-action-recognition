# UCF101 Video Action Recognition

### Deep Learning | CNN + LSTM, GRU & RNN | PyTorch

A deep learning project that classifies human actions in videos using Convolutional Neural Networks (CNNs) and Recurrent Neural Networks (RNNs). Built with PyTorch using a 10-class subset of the UCF101 Human Action Recognition dataset.

The project explores spatial feature extraction using pretrained ResNet18 and temporal sequence modelling using LSTM, GRU and vanilla RNN architectures.

---

## Results at a Glance

| Test Accuracy | Correct Predictions | Action Classes |
|:---:|:---:|:---:|
| **97.15%** | **375 / 386** | **10** |

| Best Validation Accuracy | Selected Architecture | Selected Frame Count |
|:---:|:---:|:---:|
| **100.00%** | **Fine-tuned LSTM** | **4 frames** |

*Validation and official test results are reported separately. The 100% result is validation accuracy; the final test accuracy is 97.15%.*

---

## Project Overview

Video action recognition involves identifying human activities from sequences of video frames. Unlike traditional image classification, this task requires a model to learn both spatial information from individual frames and temporal patterns across a sequence.

This project implements a CNN-RNN architecture where:

- **ResNet18** extracts spatial features from video frames.
- **LSTM, GRU and vanilla RNN** process the extracted feature sequences.
- A fully connected classification layer predicts one of ten human action categories.

The project investigates:

1. Frozen CNN feature extraction versus CNN fine-tuning.
2. Performance differences between LSTM, GRU and vanilla RNN.
3. The effect of sampling 4, 8 and 16 frames per video.
4. Generalisation performance on the official UCF101 test split.

---

## Dataset

The project uses a 10-class subset of the [UCF101 Human Action Recognition Dataset](https://www.crcv.ucf.edu/data/UCF101.php).

### Selected action classes

| No. | Action Class |
|:---:|---|
| 1 | ApplyEyeMakeup |
| 2 | Archery |
| 3 | BabyCrawling |
| 4 | Basketball |
| 5 | Biking |
| 6 | Diving |
| 7 | PlayingGuitar |
| 8 | Rowing |
| 9 | Surfing |
| 10 | WalkingWithDog |

### Dataset distribution

The official UCF101 Split 1 annotations were used. The 1,000 videos in the official training split were divided into training and validation subsets, while the official test set was kept separate.

| Dataset Split | Number of Videos |
|---|---:|
| Training | 800 |
| Validation | 200 |
| Official Test | 386 |
| **Total** | **1,386** |

The original video dataset is not included in this repository due to its size. Users must download UCF101 separately.

---

## Model Architecture

The architecture combines spatial feature extraction and temporal sequence learning.

### Pipeline

```text
             Input Video
                  |
                  v
          Video Frame Sampling
                  |
                  v
         Frame Preprocessing
          (224 x 224 RGB)
                  |
                  v
          Pretrained ResNet18
          Spatial Feature Extraction
                  |
                  v
          512-D Feature Vectors
                  |
                  v
        Recurrent Neural Network
          LSTM / GRU / RNN
                  |
                  v
          Dropout + Linear Layer
                  |
                  v
          Action Classification
                  |
                  v
            10 Action Classes
```

### Architecture components

**1. Frame sampling**

Videos are decoded and evenly spaced frames are selected. Experiments were conducted using 4, 8 and 16 frames per video.

**2. Preprocessing**

- Frames are converted from BGR to RGB.
- Images are resized to 224 × 224 pixels.
- ImageNet mean and standard deviation normalisation is applied.

**3. CNN feature extraction**

A pretrained ResNet18 model extracts a 512-dimensional feature vector from each frame. Its final classification layer is removed.

**4. Temporal modelling**

The extracted frame features are passed into one of three recurrent architectures:

- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)
- Vanilla Recurrent Neural Network (RNN)

**5. Classification**

The final recurrent output is passed through dropout and a fully connected layer to predict one of the ten action classes.

---

## Experimental Setup

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| CNN Backbone | ResNet18 |
| Pretrained Weights | ImageNet |
| Hidden Size | 256 |
| Batch Size | 8 |
| Epochs | 10 |
| Optimizer | Adam |
| CNN Learning Rate | 0.00001 |
| RNN Learning Rate | 0.001 |
| Classifier Learning Rate | 0.001 |
| Input Resolution | 224 × 224 |
| Hardware | NVIDIA RTX 3090, 24GB VRAM |

For fine-tuning experiments, separate learning rates were used for the CNN, recurrent network and classifier.

---

## Experimental Results

### 1. Frozen CNN vs Fine-Tuned CNN

The first experiment compared a frozen ResNet18 feature extractor against a fine-tuned ResNet18 using an LSTM temporal model.

| Configuration | Best Validation Accuracy | Training Time |
|---|---:|---:|
| Frozen CNN + LSTM | 98.00% | 3.87 min |
| Fine-tuned CNN + LSTM | **99.50%** | 3.81 min |

Fine-tuning improved validation accuracy by 1.5 percentage points.

### Training and validation loss

**Frozen CNN + LSTM**

![Frozen CNN LSTM Loss](outputs/plots/lstm_frozen_corrected_loss.png)

**Fine-tuned CNN + LSTM**

![Fine-tuned LSTM Loss](outputs/plots/lstm_finetuned_loss.png)

### 2. Recurrent Architecture Comparison

LSTM, GRU and vanilla RNN were compared using 8 sampled frames per video.

| Architecture | Best Validation Accuracy | Training Time | Total Parameters |
|---|---:|---:|---:|
| LSTM | **99.50%** | 3.81 min | 11,967,562 |
| GRU | 99.00% | **3.73 min** | 11,770,442 |
| Vanilla RNN | 99.00% | 4.02 min | **11,376,202** |

LSTM achieved the highest validation accuracy. GRU had the shortest training time, while vanilla RNN had the fewest parameters.

### Training loss comparison

| LSTM | GRU | Vanilla RNN |
|:---:|:---:|:---:|
| ![LSTM Loss](outputs/plots/lstm_finetuned_loss.png) | ![GRU Loss](outputs/plots/gru_finetuned_loss.png) | ![RNN Loss](outputs/plots/rnn_finetuned_loss.png) |

### 3. Effect of Number of Sampled Frames

The fine-tuned LSTM was evaluated using different numbers of frames per video.

| Frames per Video | Best Validation Accuracy | Training Time |
|---|---:|---:|
| 4 | **100.00%** | **3.42 min** |
| 8 | 99.50% | 3.81 min |
| 16 | 99.00% | 4.98 min |

The 4-frame configuration achieved the highest validation accuracy and lowest training time in these experiments.

### Frame-count training curves

| 4 Frames | 16 Frames |
|:---:|:---:|
| ![4 Frame LSTM Loss](outputs/plots/lstm_frames4_loss.png) | ![16 Frame LSTM Loss](outputs/plots/lstm_frames16_loss.png) |

---

## Final Test Evaluation

The selected model was the fine-tuned LSTM using 4 sampled frames per video.

It was evaluated on the official UCF101 Split 1 test set, consisting of 386 videos.

### Final performance

| Metric | Result |
|---|---:|
| Test Accuracy | **97.15%** |
| Test Loss | 0.0942 |
| Correct Predictions | 375 |
| Misclassified Videos | 11 |
| Total Test Videos | 386 |

### Confusion Matrix

The confusion matrix illustrates the model's classification performance across the ten action categories.

![Confusion Matrix](outputs/plots/confusion_matrix.png)

### Classification Report

| Action Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| ApplyEyeMakeup | 1.00 | 1.00 | 1.00 |
| Archery | 1.00 | 0.83 | 0.91 |
| BabyCrawling | 1.00 | 1.00 | 1.00 |
| Basketball | 0.97 | 1.00 | 0.99 |
| Biking | 0.90 | 1.00 | 0.95 |
| Diving | 0.88 | 1.00 | 0.94 |
| PlayingGuitar | 1.00 | 1.00 | 1.00 |
| Rowing | 1.00 | 1.00 | 1.00 |
| Surfing | 1.00 | 1.00 | 1.00 |
| WalkingWithDog | 1.00 | 0.89 | 0.94 |
| **Overall Accuracy** | | | **0.97** |

Five classes achieved perfect precision, recall and F1-score: ApplyEyeMakeup, BabyCrawling, PlayingGuitar, Rowing and Surfing.

---

## Error Analysis

The final model misclassified 11 out of 386 test videos.

Two notable failure cases were identified:

### 1. Archery

Seven Archery videos were misclassified:
- Six were classified as Diving.
- One was classified as Basketball.

This may indicate confusion caused by shared visual or movement patterns between certain video sequences. Further visual inspection would be needed to establish the cause.

### 2. WalkingWithDog

Four WalkingWithDog videos were classified as Biking.

One possible explanation is that the model relied on general outdoor or motion-related visual features rather than distinctive features associated with the presence of a dog.

These explanations are hypotheses rather than confirmed causes.

---

## Project Structure

```text
ucf101-video-action-recognition/
│
├── data/
│   └── ucf101/
│       └── ucfTrainTestlist/
│
├── models/
│   └── sequence_model.py
│
├── outputs/
│   ├── checkpoints/
│   │   ├── best_lstm_frames4.pth
│   │   ├── best_lstm_finetuned.pth
│   │   ├── best_lstm_frozen_corrected.pth
│   │   ├── best_gru_finetuned.pth
│   │   ├── best_rnn_finetuned.pth
│   │   └── ...
│   │
│   └── plots/
│       ├── confusion_matrix.png
│       ├── lstm_finetuned_loss.png
│       ├── lstm_frozen_corrected_loss.png
│       ├── gru_finetuned_loss.png
│       ├── rnn_finetuned_loss.png
│       ├── lstm_frames4_loss.png
│       └── lstm_frames16_loss.png
│
├── data_loader.py
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/FMuthoniMwangi/ucf101-video-action-recognition.git
cd ucf101-video-action-recognition
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the UCF101 dataset and official recognition task annotations.

Place the selected class videos in:

```text
data/ucf101/videos/UCF-101/
```

Place the official annotation files in:

```text
data/ucf101/ucfTrainTestlist/
```

The original video dataset is not included in this repository.

---

## Running the Project

### Train the model

```bash
python train.py
```

Training configurations can be adjusted in `train.py`, including:

- Recurrent architecture.
- Number of sampled frames.
- Number of epochs.
- Batch size.
- Learning rates.
- CNN freezing or fine-tuning.

### Evaluate the model

```bash
python evaluate.py
```

The evaluation script loads the selected model checkpoint and evaluates it using the official test split.

---

## Technologies Used

- **Python** – Programming language
- **PyTorch** – Deep learning framework
- **Torchvision** – Pretrained ResNet18 model
- **OpenCV** – Video decoding and frame extraction
- **NumPy** – Numerical processing
- **Scikit-learn** – Data splitting and evaluation metrics
- **Matplotlib** – Training visualisations
- **Seaborn** – Confusion matrix visualisation
- **CUDA** – GPU acceleration

---

## Key Findings

- Fine-tuning the pretrained ResNet18 improved validation accuracy compared with keeping the CNN frozen.
- LSTM achieved the highest validation accuracy among the three recurrent architectures.
- GRU offered a slightly faster training time than LSTM in the experiments.
- The vanilla RNN had the lowest parameter count.
- Increasing the number of sampled frames did not improve validation performance.
- The 4-frame fine-tuned LSTM achieved **97.15% accuracy on the official test set**.

---

## Author

**Faith Mwangi**

Data Science and Analytics | Deep Learning | Machine Learning

GitHub: [@FMuthoniMwangi](https://github.com/FMuthoniMwangi)

**Repository:** [UCF101 Video Action Recognition](https://github.com/FMuthoniMwangi/ucf101-video-action-recognition)

---

*Developed as a deep learning project exploring CNN-based spatial feature extraction and recurrent neural networks for video action recognition.*
