import os
import random
import shutil

# -----------------------------------
# 1. CONFIGURACIÓN
# -----------------------------------

DATASET_ORIGINAL = "dataset"
DATASET_FINAL = "dataset_final"

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

SEMILLA = 42

random.seed(SEMILLA)

# -----------------------------------
# 2. CREAR CARPETAS
# -----------------------------------

conjuntos = [
    "train",
    "validation",
    "test"
]

letras = list("AEIOU")

for conjunto in conjuntos:

    for letra in letras:

        ruta = os.path.join(
            DATASET_FINAL,
            conjunto,
            letra
        )

        os.makedirs(
            ruta,
            exist_ok=True
        )

print("Carpetas creadas correctamente.")

# -----------------------------------
# 3. ORGANIZAR LAS IMÁGENES
# -----------------------------------

for letra in letras:

    carpeta_origen = os.path.join(
        DATASET_ORIGINAL,
        letra
    )

    if not os.path.exists(carpeta_origen):
        continue

    imagenes = [
        archivo
        for archivo in os.listdir(carpeta_origen)
        if archivo.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    random.shuffle(imagenes)

    total = len(imagenes)

    n_train = int(total * TRAIN_RATIO)
    n_val = int(total * VAL_RATIO)

    grupos = {
        "train": imagenes[:n_train],
        "validation": imagenes[n_train:n_train+n_val],
        "test": imagenes[n_train+n_val:]
    }

    for conjunto, archivos in grupos.items():

        for archivo in archivos:

            origen = os.path.join(
                carpeta_origen,
                archivo
            )

            destino = os.path.join(
                DATASET_FINAL,
                conjunto,
                letra,
                archivo
            )

            shutil.copy2(
                origen,
                destino
            )

    print(
        f"Letra {letra}: "
        f"{total} imágenes organizadas."
    )

print("Preparación del dataset finalizada.")