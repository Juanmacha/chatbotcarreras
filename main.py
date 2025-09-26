from fastapi import FastAPI
from pydantic import BaseModel
import pickle
from chatbot_carrera_model import ChatbotCarrera  # 👈 Importamos la clase

app = FastAPI()

# Cargar modelo entrenado
with open("chatbot_carrera.pkl", "rb") as f:
    modelo: ChatbotCarrera = pickle.load(f)

class UserInput(BaseModel):
    msg: str

@app.post("/recomendar/")
def recomendar(user_input: UserInput):
    carrera = modelo.predict(user_input.msg)
    return {"entrada": user_input.msg, "carrera_recomendada": carrera}
