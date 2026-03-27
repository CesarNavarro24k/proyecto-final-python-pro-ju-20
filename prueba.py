from ultralytics import YOLO
import cv2

# Carga el modelo (se descarga automáticamente la primera vez)
model = YOLO("yolov8n.pt")  # n = nano, el más rápido para CPU

# Abre el video
cap = cv2.VideoCapture(1)  # o 0 para webcam

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Detectar objetos en el frame
    results = model(frame, verbose=False)

    # Dibujar las detecciones sobre el frame
    annotated_frame = results[0].plot()

    # Mostrar el frame
    cv2.imshow("Detecciones", annotated_frame)

    # Presiona 'q' para salir
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()