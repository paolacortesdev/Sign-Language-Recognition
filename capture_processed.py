import cv2
import os
import mediapipe as mp

from preprocessing import procesar_mano


# -----------------------------------
# 1. CONFIGURACIÓN
# -----------------------------------

DATASET_DIR = "dataset"

letra = input(
    "¿Qué letra quieres capturar?: "
).upper().strip()

if len(letra) != 1 or letra not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    print("Debes ingresar una letra de A a Z.")
    raise SystemExit

carpeta_letra = os.path.join(
    DATASET_DIR,
    letra
)

os.makedirs(
    carpeta_letra,
    exist_ok=True
)

# Buscar siguiente número disponible
contador = 0

while os.path.exists(
    os.path.join(
        carpeta_letra,
        f"{letra}_{contador:04d}.jpg"
    )
):
    contador += 1


# -----------------------------------
# 2. CONFIGURAR MEDIAPIPE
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
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# -----------------------------------
# 3. ABRIR CÁMARA
# -----------------------------------

camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    raise SystemExit

print("Cámara iniciada correctamente.")
print("Presiona C para capturar.")
print("Presiona Q para salir.")


# -----------------------------------
# 4. CAPTURA DE IMÁGENES
# -----------------------------------

with HandLandmarker.create_from_options(opciones) as detector:

    tiempo_anterior = -1

    while True:

        ret, frame = camara.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        imagen_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        imagen_mp = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=imagen_rgb
        )

        tiempo_actual = int(
            cv2.getTickCount()
            / cv2.getTickFrequency() * 1000
        )

        tiempo_actual = max(
            tiempo_actual,
            tiempo_anterior + 1
        )

        tiempo_anterior = tiempo_actual

        resultado = detector.detect_for_video(
            imagen_mp,
            tiempo_actual
        )

        imagen_procesada = None

        if resultado.hand_landmarks:

            landmarks = resultado.hand_landmarks[0]

            imagen_procesada = procesar_mano(
                frame,
                landmarks
            )

            if imagen_procesada is not None:

                vista = cv2.resize(
                    imagen_procesada,
                    (300, 300)
                )

                cv2.imshow(
                    "Vista previa de captura",
                    vista
                )

        else:
            try:
                cv2.destroyWindow("Vista previa de captura")
            except cv2.error:
                pass

        cv2.putText(
            frame,
            f"Letra: {letra}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Imagenes: {contador}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            "Captura de senas",
            frame
        )

        tecla = cv2.waitKey(1) & 0xFF

        # Guardar imagen
        if tecla == ord('c'):

            if imagen_procesada is not None:

                while True:
                    nombre = f"{letra}_{contador:04d}.jpg"

                    ruta = os.path.join(
                        carpeta_letra,
                        nombre
                    )

                    if not os.path.exists(ruta):
                        break

                    contador += 1

                guardado = cv2.imwrite(
                    ruta,
                    imagen_procesada
                )

                if guardado:
                    contador += 1
                    print(f"Imagen guardada: {ruta}")
                else:
                    print("No se pudo guardar la imagen.")

            else:
                print("No se detectó ninguna mano.")

        elif tecla == ord('q'):
            break


# -----------------------------------
# 5. CERRAR CÁMARA
# -----------------------------------

camara.release()
cv2.destroyAllWindows()

print("Captura finalizada.")