import cv2

# Abrir la cámara del computador
camara = cv2.VideoCapture(0)

# Comprobar que la cámara funciona
if not camara.isOpened():
    print("No se pudo abrir la cámara")
    exit()

print("Cámara iniciada correctamente")

# Mantener la cámara funcionando
while True:

    # Capturar una imagen de la cámara
    ret, frame = camara.read()

    if not ret:
        print("No se pudo capturar la imagen")
        break

    # Mostrar la imagen en una ventana
    cv2.imshow("Reconocimiento de lenguaje de señas", frame)

    # Presionar Q para cerrar la cámara
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Liberar la cámara
camara.release()

# Cerrar las ventanas
cv2.destroyAllWindows()