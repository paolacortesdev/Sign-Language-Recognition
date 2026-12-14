import cv2
import mediapipe as mp

# -----------------------------------
# 1. CONFIGURACIÓN
# -----------------------------------

# Inicializar detector de manos
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Archivo del modelo detector de manos
MODEL_PATH = "hand_landmarker.task"

opciones = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Abrir cámara
camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    raise SystemExit

# -----------------------------------
# 2. DETECCIÓN EN TIEMPO REAL
# -----------------------------------

with HandLandmarker.create_from_options(opciones) as detector:

    tiempo_anterior = -1

    while True:

        ret, frame = camara.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        alto, ancho = frame.shape[:2]

        # Convertir imagen a RGB
        imagen_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        imagen_mp = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=imagen_rgb
        )

        # Tiempo del fotograma en milisegundos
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

        # Dibujar puntos de la mano
        for mano in resultado.hand_landmarks:

            for punto in mano:

                x = int(punto.x * ancho)
                y = int(punto.y * alto)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

            # Calcular límites de la mano
            xs = [int(p.x * ancho) for p in mano]
            ys = [int(p.y * alto) for p in mano]

            margen = 30

            x1 = max(0, min(xs) - margen)
            y1 = max(0, min(ys) - margen)

            x2 = min(ancho, max(xs) + margen)
            y2 = min(alto, max(ys) + margen)

            # Dibujar recuadro alrededor de la mano
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                2
            )

        # Mostrar imagen
        cv2.imshow(
            "Deteccion de manos",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

camara.release()
cv2.destroyAllWindows()