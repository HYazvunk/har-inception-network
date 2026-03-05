# Human Activity Recognition Using Inception Network

A deep learning project that classifies human activities (walking, sitting, standing, etc.) from smartphone sensor data using a 1D Inception-based convolutional neural network.

## Overview

Wearable devices such as smartphones generate time-series data from accelerometer and gyroscope sensors. This project uses an **Inception architecture** adapted for 1D temporal signals to classify six different physical activities.

## Dataset

**UCI HAR Dataset** — Human Activity Recognition Using Smartphones  
https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones

- 30 subjects performing 6 activities
- 9 sensor channels: `(x, y, z)` × `(body_acc, body_gyro, total_acc)`
- Segmented into windows of 128 time steps

### Activity Classes

| Label | Activity |
|-------|----------|
| 0 | Walking |
| 1 | Walking Upstairs |
| 2 | Walking Downstairs |
| 3 | Sitting |
| 4 | Standing |
| 5 | Laying |

## Project Structure

```
├── 1_load_and_segment.py    # Load raw sensor data and save as numpy arrays
├── 2_preprocessing.py       # StandardScaler normalization & one-hot encoding
├── inception_model.py       # 1D Inception module and model architecture
├── 4_train.py               # Model training with early stopping & checkpoints
├── 5_test.py                # Evaluation: classification report & confusion matrix
├── requirements.txt         # Python dependencies
└── README.md
```

## Model Architecture

The model uses two stacked **Inception modules**, each containing parallel 1D convolutions with kernel sizes of 1, 3, and 5, plus a max-pooling branch. This multi-scale feature extraction captures both short-term and long-term temporal patterns in the sensor data.

```
Input (128, 9)
    → Inception Module (filters=32) → BatchNorm
    → Inception Module (filters=32) → BatchNorm
    → GlobalAveragePooling1D
    → Dense(32, relu) → Dropout(0.3)
    → Dense(6, softmax)
```

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

Download and extract the [UCI HAR Dataset](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones) into the project root directory.

### 3. Run Pipeline

```bash
# Step 1: Load and segment raw sensor data
python 1_load_and_segment.py

# Step 2: Normalize features and encode labels
python 2_preprocessing.py

# Step 3: Train the Inception model
python 4_train.py

# Step 4: Evaluate on test set
python 5_test.py
```

## Results

The model outputs:
- **Training/Validation loss and accuracy curves** (`training_history.png`)
- **Classification report** with precision, recall, and F1-score per activity
- **Confusion matrix** heatmap (`confusion_matrix.png`)

## Technologies

- Python 3.10+
- TensorFlow / Keras
- NumPy, Scikit-learn
- Matplotlib, Seaborn
