# Cat vs Dog Model Comparison

A computer-vision classification project that compares **K-Nearest Neighbors (KNN)**, **logistic regression**, a small **fully connected neural network**, and a **convolutional neural network (CNN)** on a two-class cat-versus-dog image dataset.

The project is useful as a compact example of how the same image-classification problem behaves when approached with traditional machine-learning algorithms and neural networks. Images are resized and normalized once, then represented differently depending on the model: traditional classifiers receive flattened pixel vectors, while the CNN keeps the original two-dimensional image structure.

## What the Project Demonstrates

- Image loading and resizing with OpenCV
- Pixel normalization
- Train/validation splitting with stratification
- Feature flattening for traditional classifiers
- Standardization for logistic regression
- Label encoding for neural-network targets
- KNN hyperparameter comparison
- Logistic-regression `C` comparison
- Dense neural-network training
- CNN training with convolution and max-pooling layers
- Validation accuracy comparison
- Final holdout-test evaluation
- Confusion-matrix generation
- Saving a trained Keras model to HDF5
- Optional prediction on additional external images

## Model Comparison

The training script compares four approaches.

### K-Nearest Neighbors

Images are flattened from `64 x 64 x 3` into a one-dimensional feature vector. Four neighborhood sizes are tried:

```text
k = 3
k = 5
k = 7
k = 9
```

### Logistic Regression

The same flattened image vectors are standardized with `StandardScaler`. Four regularization settings are compared:

```text
C = 0.01
C = 0.1
C = 1
C = 10
```

### Dense Neural Network

The fully connected network uses:

```text
Flattened 64 x 64 x 3 image
        |
        v
Dense(20, sigmoid)
        |
        v
Dense(8, sigmoid)
        |
        v
Dense(2, softmax)
```

It is trained for 10 epochs with SGD and categorical cross-entropy.

### Convolutional Neural Network

The CNN keeps the spatial image structure:

```text
64 x 64 x 3
    |
    v
Conv2D(16, 3x3, ReLU)
    |
MaxPool2D(2x2)
    |
Conv2D(32, 3x3, ReLU)
    |
MaxPool2D(2x2)
    |
Flatten
    |
Dense(32, ReLU)
    |
Dense(2, Softmax)
```

The CNN is trained for 25 epochs and is saved after training.

## Historical Results from the Original Experiment

The original project report recorded these results:

| Model | Best setting in the experiment | Validation accuracy |
|---|---:|---:|
| KNN | `k = 9` | 55.25% |
| Logistic Regression | `C = 1` | 54.75% |
| Dense Neural Network | 10 epochs | 58.00% |
| CNN | 25 epochs | **65.00%** |

The selected CNN then achieved **70.00%** accuracy on the original 10-image holdout test set. The original report also recorded 75% accuracy on four separately sourced internet images.

These numbers are **historical results from the supplied project report**, not results reproduced in this repository-cleanup environment. The original training/test dataset and the four externally sourced images are intentionally not included in the public repository.

## Dataset Layout

Provide your own two-class dataset using this layout:

```text
dataset/
├── train/
│   ├── Cat/
│   │   ├── ...
│   └── Dog/
│       ├── ...
└── test/
    ├── Cat/
    │   ├── ...
    └── Dog/
        ├── ...
```

The class names come directly from the folder names. Keep the same class names in both `train` and `test`.

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Training Comparison

```bash
python cat_dog_classifier.py --dataset-dir dataset
```

The trained CNN is written to:

```text
models/best_cnn_model.h5
```

You can choose another output location:

```bash
python cat_dog_classifier.py \
  --dataset-dir dataset \
  --model-output models/my_cnn.h5
```

## Optional External Image Test

Place additional images in a directory. If you want the script to display an expected label, include `cat` or `dog` in each filename:

```text
external_images/
├── cat_example.jpg
└── dog_example.jpg
```

Run:

```bash
python cat_dog_classifier.py \
  --dataset-dir dataset \
  --external-dir external_images
```

The external directory is ignored by Git by default so locally downloaded images are not accidentally published.

## Project Structure

```text
cat-dog-cnn-model-comparison/
├── cat_dog_classifier.py
├── models/
│   └── best_cnn_model.h5
├── requirements.txt
├── README.md
└── .gitignore
```

## Pretrained Model

`models/best_cnn_model.h5` is the small trained model artifact that was already present in the project archive. Before inclusion in this public version, the HDF5 file was scanned for embedded personal names, local filesystem paths, credential patterns, API keys, tokens, and private-key markers; none were found.

The model is included so the repository preserves the output of the original experiment. Exact compatibility can depend on the TensorFlow/Keras version used to load an older HDF5 model.

## Security and Public-Repository Safety

This cleaned repository intentionally excludes:

- the original Word lab report, which contained a full name, student ID, and course information
- the original training/test dataset
- externally downloaded cat/dog photos
- image EXIF/provenance metadata from those downloaded photos
- Python `__pycache__` files
- local virtual environments
- `.env` files and common private-key/credential file types

There are **no API keys, passwords, database URLs, tokens, private keys, or cloud credentials required by this project**.

## Why the Internet Images Are Not Included

The original archive contained four images downloaded from the internet. At least one contained third-party photographer/organization metadata. Because those files are not necessary for the code and their reuse rights are not established by the archive, the public version leaves them out.

Use images you own or images whose license permits redistribution when creating public examples.

## Limitations

- Raw pixels are a weak representation for KNN and logistic regression compared with learned CNN features.
- The CNN is intentionally small.
- The historical final test set contained only 10 images, so its accuracy is not a strong estimate of real-world performance.
- No early stopping, learning-rate scheduling, or augmentation is used in this project.
- Results can vary with dataset composition, software versions, and hardware.
- An HDF5 model trained with older Keras/TensorFlow versions may need compatibility adjustments in a newer environment.

## Possible Improvements

- Add data augmentation.
- Use `tf.data` for scalable input pipelines.
- Add precision, recall, F1-score, and per-class metrics.
- Plot training/validation curves.
- Add early stopping and model checkpoints.
- Compare transfer learning models such as MobileNet or EfficientNet.
- Add a separate inference command that loads the saved model without retraining.
- Export to modern `.keras` or SavedModel format.

## Background

This repository is a cleaned technical presentation of coursework-derived code. Personal/course submission documents and externally sourced images were intentionally removed before publication.
