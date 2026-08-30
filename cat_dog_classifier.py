import argparse
from pathlib import Path

import cv2
import numpy as np
from keras import Sequential, layers
from keras.models import save_model
from keras.utils import to_categorical
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler


IMG_SIZE = 64


def load_labeled_images(folder: Path):
    """Load images stored in class subfolders such as Cat/ and Dog/."""
    images = []
    labels = []

    for class_dir in sorted(folder.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.iterdir()):
            if not image_path.is_file():
                continue

            image = cv2.imread(str(image_path))
            if image is None:
                continue

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
            image = image / 255.0
            images.append(image)
            labels.append(class_dir.name)

    return np.array(images), np.array(labels)


def load_external_images(folder: Path):
    """Load optional external images and infer expected labels from filenames."""
    images = []
    labels = []
    names = []

    if not folder.is_dir():
        return np.array(images), labels, names

    for image_path in sorted(folder.iterdir()):
        if not image_path.is_file():
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
        image = image / 255.0
        images.append(image)
        names.append(str(image_path))

        filename = image_path.name.lower()
        if "cat" in filename:
            labels.append("Cat")
        elif "dog" in filename:
            labels.append("Dog")
        else:
            labels.append("Unknown")

    return np.array(images), labels, names


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare KNN, logistic regression, a dense neural network, and a CNN on cat/dog images."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Dataset root containing train/ and test/ class folders.",
    )
    parser.add_argument(
        "--external-dir",
        type=Path,
        default=None,
        help="Optional directory of additional images whose filenames contain cat or dog.",
    )
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/best_cnn_model.h5"),
        help="Where to save the trained CNN model.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train_dir = args.dataset_dir / "train"
    test_dir = args.dataset_dir / "test"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            "Expected dataset-dir to contain train/ and test/ class folders."
        )

    images, labels = load_labeled_images(train_dir)
    final_test_images, final_test_labels = load_labeled_images(test_dir)

    if len(images) == 0:
        raise ValueError("No training images were found.")
    if len(final_test_images) == 0:
        raise ValueError("No final-test images were found.")

    train_images, val_images, y_train, y_val = train_test_split(
        images,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    train_flat = train_images.reshape(len(train_images), -1)
    val_flat = val_images.reshape(len(val_images), -1)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_flat)
    val_scaled = scaler.transform(val_flat)

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_val_encoded = label_encoder.transform(y_val)
    y_train_categorical = to_categorical(y_train_encoded)
    y_val_categorical = to_categorical(y_val_encoded)

    knn_models = []
    for k in [3, 5, 7, 9]:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(train_flat, y_train)
        knn_models.append((k, model))

    logistic_models = []
    for c_value in [0.01, 0.1, 1, 10]:
        model = LogisticRegression(C=c_value, max_iter=1000)
        model.fit(train_scaled, y_train)
        logistic_models.append((c_value, model))

    nn_model = Sequential([
        layers.Dense(20, activation="sigmoid"),
        layers.Dense(8, activation="sigmoid"),
        layers.Dense(2, activation="softmax"),
    ])
    nn_model.compile(
        optimizer="SGD",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    nn_model.fit(
        train_flat,
        y_train_categorical,
        validation_data=(val_flat, y_val_categorical),
        epochs=10,
        batch_size=32,
    )

    cnn_model = Sequential([
        layers.Conv2D(16, (3, 3), activation="relu", input_shape=(64, 64, 3)),
        layers.MaxPool2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPool2D((2, 2)),
        layers.Flatten(),
        layers.Dense(32, activation="relu"),
        layers.Dense(2, activation="softmax"),
    ])
    cnn_model.compile(
        optimizer="SGD",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    cnn_model.fit(
        train_images,
        y_train_categorical,
        validation_data=(val_images, y_val_categorical),
        epochs=25,
        batch_size=32,
    )

    knn_results = []
    for k, model in knn_models:
        predictions = model.predict(val_flat)
        accuracy = accuracy_score(y_val, predictions)
        knn_results.append((k, accuracy, model))

    logistic_results = []
    for c_value, model in logistic_models:
        predictions = model.predict(val_scaled)
        accuracy = accuracy_score(y_val, predictions)
        logistic_results.append((c_value, accuracy, model))

    _, nn_accuracy = nn_model.evaluate(val_flat, y_val_categorical)
    _, cnn_accuracy = cnn_model.evaluate(val_images, y_val_categorical)

    print("\nKNN")
    for k, accuracy, _ in knn_results:
        print("k =", k, "accuracy =", round(accuracy * 100, 2), "%")

    print("\nLogistic Regression")
    for c_value, accuracy, _ in logistic_results:
        print("C =", c_value, "accuracy =", round(accuracy * 100, 2), "%")

    best_knn = max(knn_results, key=lambda result: result[1])
    best_logistic = max(logistic_results, key=lambda result: result[1])

    print("\nComparison")
    print("KNN best k =", best_knn[0], "accuracy =", round(best_knn[1] * 100, 2), "%")
    print("Logistic best C =", best_logistic[0], "accuracy =", round(best_logistic[1] * 100, 2), "%")
    print("NN accuracy =", round(nn_accuracy * 100, 2), "%")
    print("CNN accuracy =", round(cnn_accuracy * 100, 2), "%")

    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    save_model(cnn_model, str(args.model_output))
    print("\nmodel saved:", args.model_output)

    final_predictions = cnn_model.predict(final_test_images)
    final_predictions = np.argmax(final_predictions, axis=1)
    final_predictions = label_encoder.inverse_transform(final_predictions)
    final_accuracy = accuracy_score(final_test_labels, final_predictions)

    print("\nFinal Test")
    print("accuracy =", round(final_accuracy * 100, 2), "%")
    for actual, predicted in zip(final_test_labels, final_predictions):
        print("actual =", actual, "predicted =", predicted)

    print("confusion matrix")
    print(confusion_matrix(final_test_labels, final_predictions))

    if args.external_dir is not None:
        external_images, external_labels, external_names = load_external_images(args.external_dir)
        print("\nExternal Image Test")
        if len(external_images) == 0:
            print("No readable external images were found.")
        else:
            predictions = cnn_model.predict(external_images)
            predictions = np.argmax(predictions, axis=1)
            predictions = label_encoder.inverse_transform(predictions)
            for name, expected, predicted in zip(external_names, external_labels, predictions):
                print("image =", name, "expected =", expected, "predicted =", predicted)


if __name__ == "__main__":
    main()
