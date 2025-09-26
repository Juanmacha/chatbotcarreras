import pickle
from chatbot_carrera_model import ChatbotCarrera

# Datos de entrenamiento
X = [
    "me gustan los números y las matemáticas",
    "me encanta programar y resolver problemas",
    "me interesa la biología y la química",
    "me gusta dibujar y diseñar cosas",
    "me apasiona leer y escribir historias"
]
y = [
    "Ingeniería",
    "Ciencias de la Computación",
    "Medicina",
    "Diseño Gráfico",
    "Literatura"
]

# Entrenar modelo
chatbot = ChatbotCarrera()
chatbot.train(X, y)

# Guardar modelo entrenado
with open("chatbot_carrera.pkl", "wb") as f:
    pickle.dump(chatbot, f)

print("Modelo entrenado y guardado en chatbot_carrera.pkl")
