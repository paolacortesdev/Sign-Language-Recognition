import os
import tensorflow as tf

from cnn_model import crear_modelo


# -----------------------------------
# 1. CONFIGURACIÓN
# -----------------------------------

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 20

DATASET_DIR = "dataset_final"

CLASES = ["A", "E", "I", "O", "U"]


# -----------------------------------
# 2. CARGAR IMÁGENES
# -----------------------------------

train_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    class_names=CLASES,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=42
)

validation_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "validation"),
    class_names=CLASES,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)


# -----------------------------------
# 3. CREAR Y COMPILAR MODELO
# -----------------------------------

modelo = crear_modelo()

modelo.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# -----------------------------------
# 4. ENTRENAMIENTO
# -----------------------------------

historial = modelo.fit(
    train_data,
    validation_data=validation_data,
    epochs=EPOCHS
)


# -----------------------------------
# 5. GUARDAR MODELO
# -----------------------------------

os.makedirs("models", exist_ok=True)

modelo.save("models/modelo_vocales.keras")

print("Modelo entrenado y guardado correctamente.")