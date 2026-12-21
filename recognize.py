import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

from preprocessing import procesar_mano


# -----------------------------------
# 1. CONFIGURACIÓN
# -----------------------------------

MODEL_PATH = "models/modelo_vocales.keras"
HAND_MODEL_PATH = "hand_landmarker.task"

CLASES = ["A", "E", "I", "O", "U"]

UMBRAL_CONFIANZA = 0.75


# -----------------------------------
# 2. CARGAR MODELO ENTRENADO
# -----------------------------------

modelo = tf.keras.models.load_model(MODEL_PATH)

print("Modelo de vocales cargado correctamente.")


# -----------------------------------
# 3. CONFIGURAR MEDIAPIPE
# -----------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

opciones = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# -----------------------------------
# 4. ABRIR CÁMARA
# -----------------------------------

camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    raise SystemExit


# -----------------------------------
# 5. RECONOCIMIENTO EN DIRECTO
# -----------------------------------

with HandLandmarker.create_from_options(opciones) as detector:

    tiempo_anterior = -1

    while True:

        ret, frame = camara.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Convertir a RGB para MediaPipe
        imagen_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        imagen_mp = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=imagen_rgb
        )

        # Calcular tiempo del fotograma
        tiempo_actual = int(
            cv2.getTickCount()
            / cv2.getTickFrequency() * 1000
        )

        tiempo_actual = max(
            tiempo_actual,
            tiempo_anterior + 1
        )

        tiempo_anterior = tiempo_actual

        # Detectar mano
        resultado = detector.detect_for_video(
            imagen_mp,
            tiempo_actual
        )

        texto = "No se detecta mano"
        color = (0, 0, 255)

        if resultado.hand_landmarks:

            landmarks = resultado.hand_landmarks[0]

            # Procesar imagen
            imagen_procesada = procesar_mano(
                frame,
                landmarks
            )

            if imagen_procesada is not None:

                # Convertir BGR a RGB
                imagen_procesada = cv2.cvtColor(
                    imagen_procesada,
                    cv2.COLOR_BGR2RGB
                )

                # Preparar dimensiones
                imagen_entrada = np.expand_dims(
                    imagen_procesada,
                    axis=0
                )

                # Predecir vocal
                predicciones = modelo.predict(
                    imagen_entrada,
                    verbose=0
                )[0]

                indice = np.argmax(predicciones)

                confianza = float(
                    predicciones[indice]
                )

                if confianza >= UMBRAL_CONFIANZA:

                    letra = CLASES[indice]

                    texto = (
                        f"Letra: {letra} "
                        f"({confianza*100:.1f}%)"
                    )

                    color = (0, 255, 0)

                else:

                    texto = "No reconocida"
                    color = (0, 165, 255)

        # Mostrar resultado
        cv2.putText(
            frame,
            texto,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        cv2.imshow(
            "Reconocimiento de vocales",
            frame
        )

        # Presionar Q para salir
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


# -----------------------------------
# 6. CERRAR CÁMARA
# -----------------------------------

camara.release()
cv2.destroyAllWindows()