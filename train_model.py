"""Train a small CNN. For meaningful results, replace the synthetic demo data
with a properly labelled real thermal-image dataset in dataset/normal and dataset/anomaly.
"""
from pathlib import Path
import tensorflow as tf

DATA_DIR = Path("dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

if not (DATA_DIR / "normal").exists() or not (DATA_DIR / "anomaly").exists():
    raise SystemExit("Dataset folders missing. Run python generate_demo_dataset.py first.")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="training", seed=123,
    image_size=(64, 64), batch_size=16, label_mode="binary"
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR, validation_split=0.2, subset="validation", seed=123,
    image_size=(64, 64), batch_size=16, label_mode="binary"
)
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(300).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(64, 64, 3)),
    tf.keras.layers.Rescaling(1./255),
    tf.keras.layers.Conv2D(16, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dropout(0.25),
    tf.keras.layers.Dense(1, activation="sigmoid")
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall()])
model.summary()
model.fit(train_ds, validation_data=val_ds, epochs=8)
model.save(MODEL_DIR / "thermalsense_cnn.keras")
print("Saved model to models/thermalsense_cnn.keras")
print("IMPORTANT: metrics from synthetic demo images do not represent real-world accuracy.")
