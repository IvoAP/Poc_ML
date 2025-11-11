import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np


app = FastAPI(title="API de Predição de Íris", version="1.0")

# Carregar o modelo e o scaler
try:
    model = joblib.load('iris_model.joblib')
    scaler = joblib.load('iris_scaler.joblib')
    print("Modelo e Scaler carregados com sucesso.")
except FileNotFoundError:
    print("Erro: Arquivos 'iris_model.joblib' ou 'iris_scaler.joblib' não encontrados.")
    model = None
    scaler = None

# Nomes das classes
target_names = ['setosa', 'versicolor', 'virginica']

# Definir o modelo de dados de entrada (Pydantic)
# Isso garante que a API receba os dados no formato correto.
class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float
    
    # Exemplo de dados para a documentação
    class Config:
        json_schema_extra = {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }

# Rota default
@app.get("/")
def read_root():
    return {"status": "API está no ar!"}

# Criar a rota de predição
@app.post("/predict")
def predict_iris(features: IrisFeatures):
    if model is None or scaler is None:
        return {"erro": "Modelo ou Scaler não foram carregados."}

    # Converter os dados de entrada em um array NumPy
    data = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width
    ]])

    # Aplicar o MESMO scaling que foi usado no treino
    data_scaled = scaler.transform(data)

    # Fazer a predição
    prediction_index = model.predict(data_scaled)
    
    # Obter as probabilidades (confiança)
    probabilities = model.predict_proba(data_scaled)
    
    # Formatar a saída
    predicted_species = target_names[prediction_index[0]]
    confidence = float(np.max(probabilities))

    return {
        "predicao": predicted_species,
        "indice_predito": int(prediction_index[0]),
        "confianca": f"{confidence:.4f}",
        "probabilidades_por_classe": {
            target_names[i]: float(probabilities[0][i]) for i in range(len(target_names))
        }
    }

if __name__ == "__main__":
    # Para rodar: execute no terminal -> uvicorn deploy:app --reload
    uvicorn.run(app, host="127.0.0.1", port=8000)