import tensorflow as tf

from tensorflow.keras import layers, models


# -----------------------------------
# 1. CONFIGURACIÓN DEL MODELO
# -----------------------------------

IMG_SIZE = 128

NUM_CLASSES = 5


# -----------------------------------
# 2. CREAR RED NEURONAL CNN
# -----------------------------------

def crear_modelo():

    modelo = models.Sequential([

        # Capa de entrada
        layers.Input(
            shape=(IMG_SIZE, IMG_SIZE, 3)
        ),

        # Normalización de imágenes
        layers.Rescaling(1./255),

        # Primera capa convolucional
        layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Segunda capa convolucional
        layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Tercera capa convolucional
        layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        layers.MaxPooling2D(
            (2, 2)
        ),

        # Convertir características
        layers.Flatten(),

        # Capa completamente conectada
        layers.Dense(
            128,
            activation="relu"
        ),

        # Reducir sobreajuste
        layers.Dropout(0.5),

        # Capa de salida
        layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )

    ])

    return modelo


# -----------------------------------
# 3. COMPILAR MODELO
# -----------------------------------

modelo = crear_modelo()

modelo.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


# -----------------------------------
# 4. MOSTRAR ARQUITECTURA
# -----------------------------------

modelo.summary()