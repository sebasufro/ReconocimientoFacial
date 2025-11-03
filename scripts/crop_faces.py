# scripts/crop_faces.py
import os
from PIL import Image
from facenet_pytorch import MTCNN
import torch
import numpy as np
from tqdm import tqdm # Para una barra de progreso visual

# --- Configuración de Directorios ---
RAW_DATA_DIR = 'data/'
CROPPED_DATA_DIR = 'data/cropped/'
INPUT_CLASSES = ['me', 'not_me']

# --- Configuración de MTCNN ---
# MTCNN (Multi-task Cascaded Convolutional Networks) se usa para detectar y alinear rostros.
# device: 'cuda' si está disponible, sino 'cpu'.
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Usando dispositivo: {device}')

# Inicializar MTCNN
# image_size=160: tamaño final del recorte 
# margin=0: sin margen extra alrededor del rostro detectado.
# min_face_size=20: Ignora rostros muy pequeños.
mtcnn = MTCNN(
    image_size=160,
    margin=0,
    min_face_size=20,
    thresholds=[0.6, 0.7, 0.7],
    factor=0.709,
    post_process=True,
    device=device
)

def crop_faces():
    """Detecta, recorta y normaliza rostros de las imágenes crudas."""
    print("Iniciando detección y recorte facial...")
    
    # 1. Crear directorios de salida
    for class_name in INPUT_CLASSES:
        os.makedirs(os.path.join(CROPPED_DATA_DIR, class_name), exist_ok=True)
    
    # 2. Procesar cada clase de datos
    for class_name in INPUT_CLASSES:
        class_input_dir = os.path.join(RAW_DATA_DIR, class_name)
        class_output_dir = os.path.join(CROPPED_DATA_DIR, class_name)
        
        # 3. Listar archivos de imagen
        image_files = [f for f in os.listdir(class_input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"\nProcesando {len(image_files)} imágenes para la clase: **{class_name}**")
        
        # 4. Procesar y guardar
        for filename in tqdm(image_files):
            raw_path = os.path.join(class_input_dir, filename)
            cropped_path = os.path.join(class_output_dir, filename)

            try:
                img = Image.open(raw_path)
                
                # Detectar y obtener el tensor del rostro recortado (160x160)
                # La función mtcnn(img, save_path) detecta, recorta, normaliza y guarda la imagen.
                face_tensor = mtcnn(img, save_path=cropped_path)
                
                if face_tensor is None:
                    # Si no se detecta el rostro o la calidad es baja
                    # Se recomienda no guardar la imagen y registrar el error.
                    print(f"Advertencia: No se detectó un rostro en {filename}. Imagen omitida.")
                    if os.path.exists(cropped_path):
                        os.remove(cropped_path) # Eliminar archivo vacío si se creó
                    continue
                    
            except Exception as e:
                print(f"Error procesando {filename}: {e}")
                continue

    print("\n¡Detección y recorte completado! Los archivos normalizados están en `data/cropped/`.")


if __name__ == '__main__':
    crop_faces()