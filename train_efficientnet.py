
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score
)

# 1. Configuration

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

IMG_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 15
SEED = 42

tf.keras.utils.set_random_seed(SEED)

print("Starting EfficientNetB0 Training...")

# 2. Load Dataset

metadata = pd.read_csv(
    DATASET_DIR / "HAM10000_metadata.csv"
)

image_paths = {
    path.stem: str(path)
    for path in DATASET_DIR.rglob("*.jpg")
}

metadata["path"] = metadata["image_id"].map(image_paths)

if metadata["path"].isna().any():
    raise ValueError("Some dataset images are missing.")

class_names = sorted(metadata["dx"].unique())

class_mapping = {
    name: index
    for index, name in enumerate(class_names)
}

metadata["label"] = metadata["dx"].map(class_mapping)

# 3. Use the Same Dataset Split

lesions = metadata[["lesion_id", "dx"]].drop_duplicates(
    subset="lesion_id"
)

train_lesions, temp_lesions = train_test_split(
    lesions,
    test_size=0.30,
    random_state=SEED,
    stratify=lesions["dx"]
)

val_lesions, test_lesions = train_test_split(
    temp_lesions,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_lesions["dx"]
)

train_df = metadata[
    metadata["lesion_id"].isin(train_lesions["lesion_id"])
]

val_df = metadata[
    metadata["lesion_id"].isin(val_lesions["lesion_id"])
]

test_df = metadata[
    metadata["lesion_id"].isin(test_lesions["lesion_id"])
]

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

# 4. Image Preprocessing

def preprocess_image(path, label):

    image = tf.io.read_file(path)

    image = tf.image.decode_jpeg(
        image, channels=3
    )

    image = tf.image.resize(
        image, (IMG_SIZE, IMG_SIZE)
    )

    image = tf.cast(image, tf.float32)

    return image, label


def create_dataset(dataframe, training=False):

    dataset = tf.data.Dataset.from_tensor_slices(
        (
            dataframe["path"].astype(str).to_numpy(),
            dataframe["label"].to_numpy(dtype=np.int32)
        )
    )

    if training:
        dataset = dataset.shuffle(
            len(dataframe),
            seed=SEED
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    return dataset.prefetch(tf.data.AUTOTUNE)


train_dataset = create_dataset(train_df, True)
val_dataset = create_dataset(val_df)
test_dataset = create_dataset(test_df)

# 5. Class Balancing

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=train_df["label"].to_numpy()
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

# 6. Data Augmentation

augmentation = models.Sequential([

    layers.RandomFlip("horizontal_and_vertical"),

    layers.RandomRotation(0.10),

    layers.RandomZoom(0.10),

    layers.RandomContrast(0.10)

])

# 7. Load Pretrained EfficientNetB0

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

# EfficientNetB0 includes input rescaling.
# Do not divide the input pixels by 255.

inputs = layers.Input(
    shape=(IMG_SIZE, IMG_SIZE, 3)
)

x = augmentation(inputs)

x = base_model(x, training=False)

x = layers.GlobalAveragePooling2D()(x)

x = layers.BatchNormalization()(x)

x = layers.Dense(256, activation="relu")(x)

x = layers.Dropout(0.4)(x)

outputs = layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = models.Model(inputs, outputs)

# 8. Compile Model

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 9. Training Callbacks

def get_callbacks():

    return [

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.000001
        )

    ]

# 10. Initial Training

print("\nTraining Classification Layers...\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=get_callbacks()
)

initial_weights = model.get_weights()

initial_predictions = model.predict(
    val_dataset,
    verbose=0
)

initial_f1 = f1_score(
    val_df["label"].to_numpy(),
    np.argmax(initial_predictions, axis=1),
    average="macro",
    zero_division=0
)

# 11. Fine-Tuning

print("\nFine-tuning EfficientNetB0...\n")

base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

for layer in base_model.layers:

    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.00001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=10,
    class_weight=class_weights,
    callbacks=get_callbacks()
)

fine_predictions = model.predict(
    val_dataset,
    verbose=0
)

fine_f1 = f1_score(
    val_df["label"].to_numpy(),
    np.argmax(fine_predictions, axis=1),
    average="macro",
    zero_division=0
)

# Select the model using validation macro F1.

if initial_f1 > fine_f1:

    model.set_weights(initial_weights)

    selected_stage = "Initial training"

else:

    selected_stage = "Fine-tuning"

print("Selected stage:", selected_stage)

# 12. Evaluate Model

val_loss, val_accuracy = model.evaluate(val_dataset)

test_loss, test_accuracy = model.evaluate(test_dataset)

print(f"\nValidation Accuracy: {val_accuracy * 100:.2f}%")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# 13. Save Model

model.save(
    BASE_DIR / "efficientnet_model.keras"
)

with open(BASE_DIR / "efficientnet_classes.json", "w") as file:

    json.dump(class_names, file, indent=4)

# 14. Accuracy Graph

train_accuracy = (
    history.history["accuracy"]
    + fine_history.history["accuracy"]
)

validation_accuracy = (
    history.history["val_accuracy"]
    + fine_history.history["val_accuracy"]
)

plt.figure(figsize=(10, 5))

plt.plot(train_accuracy, label="Training Accuracy")

plt.plot(validation_accuracy, label="Validation Accuracy")

plt.axvline(
    len(history.history["accuracy"]) - 0.5,
    linestyle="--",
    label="Fine-tuning begins"
)

plt.title("EfficientNetB0 Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "efficientnet_accuracy.png",
    dpi=150
)

plt.close()

# 15. Loss Graph

train_loss = (
    history.history["loss"]
    + fine_history.history["loss"]
)

validation_loss = (
    history.history["val_loss"]
    + fine_history.history["val_loss"]
)

plt.figure(figsize=(10, 5))

plt.plot(train_loss, label="Training Loss")

plt.plot(validation_loss, label="Validation Loss")

plt.title("EfficientNetB0 Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    BASE_DIR / "efficientnet_loss.png",
    dpi=150
)

plt.close()

# 16. Confusion Matrix

predictions = model.predict(test_dataset)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

actual_labels = test_df["label"].to_numpy()

matrix = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=np.arange(len(class_names))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    matrix,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("EfficientNetB0 Confusion Matrix")

plt.xlabel("Predicted Class")

plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    BASE_DIR / "efficientnet_confusion_matrix.png",
    dpi=150
)

plt.close()

# 17. Classification Report

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:\n")

print(report)

with open(
    BASE_DIR / "efficientnet_report.txt",
    "w"
) as file:

    file.write(report)

macro_f1 = f1_score(
    actual_labels,
    predicted_labels,
    average="macro",
    zero_division=0
)

# 18. Save Evaluation Metrics

metrics = {

    "model": "EfficientNetB0",

    "image_size": IMG_SIZE,

    "validation_accuracy": float(val_accuracy),

    "test_accuracy": float(test_accuracy),

    "validation_loss": float(val_loss),

    "test_loss": float(test_loss),

    "validation_macro_f1": float(max(initial_f1, fine_f1)),

    "macro_f1": float(macro_f1),

    "selected_stage": selected_stage,

    "training_images": len(train_df),

    "validation_images": len(val_df),

    "testing_images": len(test_df)

}

with open(
    BASE_DIR / "efficientnet_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)

print("\nEfficientNetB0 Training Completed!")

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

print(f"Macro F1-score: {macro_f1:.4f}")

print("All model files saved successfully!")
