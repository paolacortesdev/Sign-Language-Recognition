import cv2
import mediapipe as mp

from preprocessing import procesar_mano


# -----------------------------------
# CONFIGURACIÓN DE MEDIAPIPE
# -----------------------------------

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

opciones = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="hand_landmarker.task"
    ),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)


# -----------------------------------
# ABRIR CÁMARA
# -----------------------------------

camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    raise SystemExit


# -----------------------------------
# PROCESAMIENTO EN DIRECTO
# -----------------------------------

with HandLandmarker.create_from_options(opciones) as detector:

    tiempo_anterior = -1

    while True:

        ret, frame = camara.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Convertir a RGB
        imagen_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        imagen_mp = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=imagen_rgb
        )

        # Calcular tiempo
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

        # Procesar mano detectada
        if resultado.hand_landmarks:

            landmarks = resultado.hand_landmarks[0]

            imagen_procesada = procesar_mano(
                frame,
                landmarks
            )

            if imagen_procesada is not None:

                # Ampliar solo para visualizar
                vista = cv2.resize(
                    imagen_procesada,
                    (300, 300)
                )

                cv2.imshow(
                    "Mano procesada",
                    vista
                )

        else:
            # Evitar mostrar una mano anterior
            try:
                cv2.destroyWindow("Mano procesada")
            except cv2.error:
                pass

        # Mostrar cámara original
        cv2.imshow(
            "Camara original",
            frame
        )

        # Presionar Q para salir
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


camara.release()
cv2.destroyAllWindows()