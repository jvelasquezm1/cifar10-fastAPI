import requests

API_URL = "http://localhost:8000"

# Cambia esta ruta por una imagen real
imagen_path = "./dog.jpg"

with open(imagen_path, 'rb') as f:
    files = {'file': f}
    response = requests.post(f"{API_URL}/predict", files=files)
    print(response.json())
