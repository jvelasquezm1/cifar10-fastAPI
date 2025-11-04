from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
import numpy as np
import tensorflow as tf
from io import BytesIO
import uvicorn
import os

# Inicializar FastAPI
app = FastAPI(
    title="CIFAR-10 Image Classifier API",
    description="API para clasificar imágenes usando red neuronal CNN entrenada con CIFAR-10",
    version="1.0.0"
)

# Configurar CORS para permitir peticiones desde el navegador
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, especifica los orígenes permitidos
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Nombres de las clases en español
class_names = ['avión', 'coche', 'ave', 'gato', 'ciervo', 
               'perro', 'rana', 'caballo', 'barco', 'camión']

# Variable global para el modelo
model = None

@app.on_event("startup")
async def load_model():
    """Cargar el modelo al iniciar la aplicación"""
    global model
    print("🔄 Cargando modelo...")
    
    try:
        # Intenta cargar formato .keras primero
        if os.path.exists('cifar10_model.keras'):
            print("📂 Encontrado: cifar10_model.keras")
            model = tf.keras.models.load_model('cifar10_model.keras', compile=False)
            print("✅ Modelo .keras cargado exitosamente!")
        elif os.path.exists('cifar10_savedmodel'):
            print("📂 Encontrado: cifar10_savedmodel/ (usando TFSMLayer)")
            # Cargar SavedModel con Keras 3
            from keras.layers import TFSMLayer
            
            # Crear un wrapper para el SavedModel
            class SavedModelWrapper:
                def __init__(self, path):
                    self.layer = TFSMLayer(path, call_endpoint='serving_default')
                
                def predict(self, x, verbose=0):
                    # TFSMLayer espera un tensor
                    result = self.layer(tf.constant(x))
                    # Extraer las predicciones del resultado
                    # El resultado puede ser un diccionario, ajusta según tu modelo
                    if isinstance(result, dict):
                        # Intenta obtener el primer valor del diccionario
                        result = list(result.values())[0]
                    return result.numpy()
            
            model = SavedModelWrapper('cifar10_savedmodel')
            print("✅ SavedModel cargado exitosamente con TFSMLayer!")
        else:
            print("❌ Error: No se encontró el modelo")
            print("📁 Archivos en el directorio actual:")
            print(os.listdir('.'))
            raise FileNotFoundError("Modelo no encontrado.")
    except Exception as e:
        print(f"❌ Error al cargar el modelo: {e}")
        import traceback
        traceback.print_exc()
        raise


@app.get("/")
async def root():
    """Endpoint de bienvenida con información de la API"""
    return {
        "mensaje": "🖼️ API de Clasificación CIFAR-10",
        "status": "activo",
        "version": "1.0.0",
        "clases_disponibles": class_names,
        "endpoints": {
            "POST /predict": "Clasificar una imagen",
            "GET /health": "Verificar estado del servidor",
            "GET /classes": "Obtener lista de clases"
        }
    }

@app.get("/health")
async def health_check():
    """Verificar que el modelo esté cargado y listo"""
    return {
        "status": "healthy" if model is not None else "model not loaded",
        "modelo_cargado": model is not None,
        "clases": len(class_names)
    }

@app.get("/classes")
async def get_classes():
    """Obtener la lista de clases que el modelo puede predecir"""
    return {
        "clases": class_names,
        "total": len(class_names)
    }

def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Preprocesar imagen para el modelo CIFAR-10
    - Convertir a RGB si es necesario
    - Redimensionar a 32x32
    - Normalizar píxeles de [0-255] a [0-1]
    - Añadir dimensión de batch
    
    Args:
        image: Imagen PIL
        
    Returns:
        Array numpy procesado listo para predicción
    """
    # Convertir a RGB si es necesario
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Redimensionar a 32x32 (tamaño esperado por CIFAR-10)
    image = image.resize((32, 32), Image.Resampling.LANCZOS)
    
    # Convertir a array numpy
    img_array = np.array(image)
    
    # Normalizar valores de píxeles [0-255] -> [0-1]
    img_array = img_array.astype('float32') / 255.0
    
    # Añadir dimensión de batch [32, 32, 3] -> [1, 32, 32, 3]
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Clasificar una imagen subida por el usuario
    
    Args:
        file: Imagen en formato JPG, PNG, etc.
    
    Returns:
        JSON con:
        - success: bool
        - prediccion: {clase, confianza, confianza_raw}
        - todas_las_probabilidades: dict con probabilidades de todas las clases
        - imagen_info: metadatos de la imagen
    """
    try:
        # Validar tipo de archivo (más flexible)
        if file.content_type and not file.content_type.startswith('image/'):
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "El archivo debe ser una imagen"
                }
            )
        
        # Leer la imagen
        contents = await file.read()
        
        # Intentar abrir como imagen (esto detectará si es válida)
        try:
            image = Image.open(BytesIO(contents))
        except Exception as img_error:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": f"No se pudo leer la imagen: {str(img_error)}"
                }
            )
        
        # Guardar dimensiones originales
        original_size = image.size
        
        # Preprocesar
        processed_image = preprocess_image(image)
        
        # Predecir
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Crear diccionario con todas las probabilidades ordenadas
        all_predictions = {
            class_names[i]: float(predictions[0][i]) 
            for i in range(len(class_names))
        }
        
        # Ordenar por probabilidad descendente
        sorted_predictions = dict(
            sorted(all_predictions.items(), key=lambda x: x[1], reverse=True)
        )
        
        return JSONResponse(content={
            "success": True,
            "prediccion": {
                "clase": class_names[predicted_class_idx],
                "confianza": f"{confidence * 100:.2f}%",
                "confianza_raw": confidence,
                "indice_clase": int(predicted_class_idx)
            },
            "todas_las_probabilidades": sorted_predictions,
            "top_3": list(sorted_predictions.items())[:3],
            "imagen_info": {
                "nombre": file.filename,
                "formato": image.format if image.format else "unknown",
                "dimensiones_originales": original_size,
                "dimensiones_procesadas": [32, 32]
            }
        })
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e),
                "tipo_error": type(e).__name__
            }
        )

if __name__ == "__main__":
    print("🚀 Iniciando servidor FastAPI...")
    print("📖 Documentación interactiva: http://localhost:8000/docs")
    print("📊 Documentación alternativa: http://localhost:8000/redoc")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
