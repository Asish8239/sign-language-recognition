import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os

# ===============================
# CONFIGURATION
# ===============================
IMG_SIZE = (64, 64)
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4   # VERY IMPORTANT (fine-tuning)
MODEL_PATH = "models/sign_language_cnn.h5"

TRAIN_DIR = "dataset/train"
VAL_DIR = "dataset/val"

# ===============================
# CHECK MODEL EXISTS
# ===============================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Trained model not found. "
        "Ensure sign_language_cnn.h5 exists in models/ before retraining."
    )

# ===============================
# LOAD EXISTING TRAINED MODEL
# ===============================
print("[INFO] Loading existing trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

# ===============================
# DATA GENERATORS
# ===============================
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    shear_range=0.1,
    horizontal_flip=False
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

NUM_CLASSES = train_generator.num_classes
print(f"[INFO] Number of classes: {NUM_CLASSES}")

# ===============================
# COMPILE (FINE-TUNING MODE)
# ===============================
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ===============================
# CALLBACKS (CRITICAL)
# ===============================
callbacks = [
    EarlyStopping(
        monitor="val_accuracy",
        patience=5,
        restore_best_weights=True
    ),
    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

# ===============================
# TRAIN
# ===============================
print("[INFO] Starting controlled retraining...")
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ===============================
# FINAL SAVE (SAFETY)
# ===============================
model.save(MODEL_PATH)
print("[INFO] Model retraining complete and saved successfully.")
