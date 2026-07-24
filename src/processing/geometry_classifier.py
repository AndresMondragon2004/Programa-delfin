# pyrefly: ignore [missing-import]
import cv2
# pyrefly: ignore [missing-import]
import numpy as np

def classify_geometry(image_path: str):
    # 1. Lectura y Preprocesamiento (Semanas 1 y 2)
    img = cv2.imread(image_path)
    if img is None:
        print("Error: No se pudo cargar la imagen.")
        return
        
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 2. Segmentación (Semana 3)
    _, thresh = cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Morfología básica para limpiar
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 3. Extracción de Contornos y Clasificación
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        if cv2.contourArea(cnt) < 400:  # Ignorar ruido pequeño
            continue
            
        # Calcular el perímetro para la aproximación
        peri = cv2.arcLength(cnt, True)
        # Aproximar la forma geométrica basándose en el número de vértices
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        vertices = len(approx)
        
        # Obtener coordenadas para etiquetar
        x, y, w, h = cv2.boundingRect(approx)
        
        # Lógica de decisión clásica
        if vertices == 3:
            shape = "Triangulo"
            color = (0, 255, 0)  # Verde
        elif vertices == 4:
            # Distinguir entre cuadrado y rectángulo por relación de aspecto
            aspect_ratio = float(w) / h
            shape = "Cuadrado" if 0.95 <= aspect_ratio <= 1.05 else "Rectangulo"
            color = (255, 0, 0)  # Azul
        elif vertices > 5:
            shape = "Circulo"
            color = (0, 0, 255)  # Rojo
        else:
            shape = "Poligono"
            color = (0, 255, 255) # Amarillo
            
        # Dibujar los resultados en la imagen
        cv2.drawContours(img, [approx], -1, color, 3)
        cv2.putText(img, shape, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
    # Mostrar resultado
    cv2.imshow("Clasificador de Geometria - Semana 3", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Puedes generar una imagen rápida con Paint con formas básicas para probarlo
    # classify_geometry("data/raw/figuras_prueba.png")
    pass