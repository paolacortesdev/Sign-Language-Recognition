import cv2
import numpy as np


# -----------------------------------
# CONFIGURACIÓN
# -----------------------------------

IMG_SIZE = 128
MARGEN = 30


# -----------------------------------
# PROCESAMIENTO DE LA MANO
# -----------------------------------

def procesar_mano(frame, landmarks):

    alto, ancho = frame.shape[:2]

    # Obtener coordenadas de los puntos
    xs = [int(p.x * ancho) for p in landmarks]
    ys = [int(p.y * alto) for p in landmarks]

    # Calcular límites de la mano
    x1 = max(0, min(xs) - MARGEN)
    y1 = max(0, min(ys) - MARGEN)

    x2 = min(ancho, max(xs) + MARGEN)
    y2 = min(alto, max(ys) + MARGEN)

    # Recortar región de la mano
    mano = frame[y1:y2, x1:x2]

    if mano.size == 0:
        return None

    # Obtener dimensiones del recorte
    h, w = mano.shape[:2]

    # Crear imagen cuadrada
    lado = max(h, w)

    imagen_cuadrada = np.zeros(
        (lado, lado, 3),
        dtype=np.uint8
    )

    # Centrar la mano
    y_offset = (lado - h) // 2
    x_offset = (lado - w) // 2

    imagen_cuadrada[
        y_offset:y_offset+h,
        x_offset:x_offset+w
    ] = mano

    # Redimensionar a 128x128
    imagen_final = cv2.resize(
        imagen_cuadrada,
        (IMG_SIZE, IMG_SIZE)
    )

    return imagen_final