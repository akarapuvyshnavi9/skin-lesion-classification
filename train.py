
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, classification_report

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
SEED = 42

tf.keras.utils.set_random_seed(SEED)

print("Starting Skin Lesion Classification...")

# ==========================================
# 2. Load Dataset
# ==========================================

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

print("Total images:", len(metadata))
print("Classes:", class_names)
print(metadata["dx"].value_counts())

# ==========================================
# 3. Split Dataset by Lesion ID
# ==========================================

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

# ==========================================
# 4. Image Preprocessing
# ==========================================

def preprocess_image(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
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


train_dataset = create_dataset(train_df, training=True)
val_dataset = create_dataset(val_df)
test_dataset = create_dataset(test_df)

# ==========================================
# 5. Handle Class Imbalance
# ==========================================

weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(class_names)),
    y=train_df["label"].to_numpy()
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(weights)
}

print("Class weights:", class_weights)

# ==========================================
# 6. Data Augmentation
# ==========================================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.10)
])

# ==========================================
# 7. Build CNN Model
# ==========================================

model = models.Sequential([

    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    data_augmentation,

    layers.Rescaling(1.0 / 255),

    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),

    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),

    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),

    layers.Conv2D(256, 3, padding="same", activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),

    layers.Dense(
        len(class_names),
        activation="softmax"
    )
])

# ==========================================
# 8. Compile Model
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 9. Training Callbacks
# ==========================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    )
]

# ==========================================
# 10. Train Model
# ==========================================

print("\nTraining CNN model...\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ==========================================
# 11. Evaluate Model
# ==========================================

val_loss, val_accuracy = model.evaluate(val_dataset)
test_loss, test_accuracy = model.evaluate(test_dataset)

print(f"\nValidation Accuracy: {val_accuracy * 100:.2f}%")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================
# 12. Save Model and Classes
# ==========================================

model.save(BASE_DIR / "skin_lesion_model.keras")

with open(BASE_DIR / "classes.json", "w") as file:
    json.dump(class_names, file, indent=4)

print("Model saved successfully!")

# ==========================================
# 13. Accuracy and Loss Graphs
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("CNN Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(BASE_DIR / "accuracy_graph.png", dpi=150)
plt.close()

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("CNN Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(BASE_DIR / "loss_graph.png", dpi=150)
plt.close()

# ==========================================
# 14. Confusion Matrix
# ==========================================

predictions = model.predict(test_dataset)

predicted_labels = np.argmax(predictions, axis=1)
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
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Skin Lesion Classification - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=150)
plt.close()

# ==========================================
# 15. Classification Report
# ==========================================

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open(BASE_DIR / "classification_report.txt", "w") as file:
    file.write(report)

metrics = {
    "validation_accuracy": float(val_accuracy),
    "test_accuracy": float(test_accuracy),
    "validation_loss": float(val_loss),
    "test_loss": float(test_loss),
    "training_images": len(train_df),
    "validation_images": len(val_df),
    "testing_images": len(test_df)
}

with open(BASE_DIR / "metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nTraining completed successfully!")
print("All model files and evaluation graphs saved.")
