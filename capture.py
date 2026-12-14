import cv2
import os

# -----------------------------------
# 1. CONFIGURACIÓN
# -----------------------------------

# Carpeta donde guardaremos las imágenes
DATASET_DIR = "dataset"

# Tamaño de las imágenes
IMG_SIZE = 128

# Seleccionar la letra
letra = input("¿Qué letra quieres capturar?: ").upper().strip()

# Validar la letra
if len(letra) != 1 or not letra.isalpha() or not letra.isascii():
    print("Debes ingresar una sola letra de A a Z.")
    raise SystemExit

# Crear carpeta para la letra
carpeta_letra = os.path.join(DATASET_DIR, letra)

os.makedirs(carpeta_letra, exist_ok=True)

# Contar imágenes existentes
archivos = [
    f for f in os.listdir(carpeta_letra)
    if f.lower().endswith(".jpg")
]

contador = len(archivos)

# -----------------------------------
# 2. ABRIR LA CÁMARA
# -----------------------------------

camara = cv2.VideoCapture(0)

if not camara.isOpened():
    print("No se pudo abrir la cámara.")
    raise SystemExit

print("Cámara iniciada correctamente.")
print("Presiona C para capturar una imagen.")
print("Presiona Q para salir.")

# -----------------------------------
# 3. CAPTURAR IMÁGENES
# -----------------------------------

while True:

    ret, frame = camara.read()

    if not ret:
        print("Error al capturar imagen.")
        break

    # Voltear imagen horizontalmente
    frame = cv2.flip(frame, 1)

    alto, ancho = frame.shape[:2]

    # Crear región de captura centrada
    lado = min(300, ancho - 20, alto - 20)

    x1 = (ancho - lado) // 2
    y1 = (alto - lado) // 2

    x2 = x1 + lado
    y2 = y1 + lado

    # Extraer región de la mano
    mano = frame[y1:y2, x1:x2]

    # Dibujar recuadro
    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    # Mostrar letra seleccionada
    cv2.putText(
        frame,
        f"Letra: {letra}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Mostrar cantidad de imágenes
    cv2.putText(
        frame,
        f"Imagenes: {contador}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    # Mostrar cámara
    cv2.imshow("Captura de lenguaje de senas", frame)

    tecla = cv2.waitKey(1) & 0xFF

    # -----------------------------------
    # 4. GUARDAR FOTOGRAFÍA
    # -----------------------------------

    if tecla == ord('c'):

        imagen = cv2.resize(
            mano,
            (IMG_SIZE, IMG_SIZE)
        )

        # Evitar sobrescribir fotografías anteriores
        while True:
            nombre = f"{letra}_{contador:04d}.jpg"
            ruta = os.path.join(carpeta_letra, nombre)

            if not os.path.exists(ruta):
                break

            contador += 1

        guardado = cv2.imwrite(ruta, imagen)

        if guardado:
            contador += 1
            print(f"Imagen guardada: {ruta}")
        else:
            print("No se pudo guardar la imagen.")

    # Salir
    elif tecla == ord('q'):
        break

# -----------------------------------
# 5. CERRAR CÁMARA
# -----------------------------------

camara.release()
cv2.destroyAllWindows()

print("Captura finalizada.")