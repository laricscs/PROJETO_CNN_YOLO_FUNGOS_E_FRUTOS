
from pathlib import Path
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from tensorflow import keras
from ultralytics import YOLO


# Caminho raiz do projeto
BASE_DIR = Path(__file__).resolve().parent.parent

# Caminhos dos modelos
CNN_PATH = (
    BASE_DIR
    / "notebooks"
    / "cnn_classificacao"
    / "src"
    / "modelos"
    / "classificacao_folhas"
    / "cnn_plantvillage_melhor.keras"
)

YOLO_PATHS = {
    "v8": BASE_DIR / "models/yolo/v8_apple_and_tomato/weights/best.pt",
    "v9": BASE_DIR / "models/yolo/v9_apple_and_tomato/weights/best.pt",
    "v11": BASE_DIR / "models/yolo/v11_apple_and_tomato/weights/best.pt",
}

# Classes PlantVillage na ordem utilizada pelo treinamento.
# Vamos confirmar essa ordem na próxima etapa.
CLASSES_CNN = [
    "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
]

TAMANHO_IMAGEM = (128, 128)

app = FastAPI(
    title="AgroVision IA",
    description="API de classificação de folhas e detecção de frutos.",
    version="1.0.0",
)


# Carrega os modelos na inicialização do módulo
if not CNN_PATH.exists():
    raise FileNotFoundError(f"Modelo CNN não encontrado: {CNN_PATH}")

modelo_cnn = keras.models.load_model(CNN_PATH)

modelos_yolo = {}
for versao, caminho in YOLO_PATHS.items():
    if not caminho.exists():
        raise FileNotFoundError(f"Modelo YOLO {versao} não encontrado: {caminho}")
    modelos_yolo[versao] = YOLO(str(caminho))


async def ler_imagem(arquivo: UploadFile) -> Image.Image:
    """Lê e valida a imagem enviada."""
    if not arquivo.content_type or not arquivo.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Envie um arquivo de imagem válido.",
        )

    conteudo = await arquivo.read()

    if not conteudo:
        raise HTTPException(status_code=400, detail="O arquivo está vazio.")

    try:
        imagem = Image.open(BytesIO(conteudo)).convert("RGB")
        return imagem
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Não foi possível interpretar a imagem enviada.",
        )


@app.get("/")
def inicio():
    return {
        "projeto": "AgroVision IA",
        "status": "online",
        "documentacao": "/docs",
        "endpoints": [
            "/classificar-folha",
            "/detectar-fruto",
        ],
    }


@app.post("/classificar-folha")
async def classificar_folha(arquivo: UploadFile = File(...)):
    """Classifica a condição de uma folha usando a CNN."""
    imagem = await ler_imagem(arquivo)
    imagem = imagem.resize(TAMANHO_IMAGEM)

    array = np.asarray(imagem, dtype=np.float32) / 255.0
    array = np.expand_dims(array, axis=0)

    previsoes = modelo_cnn.predict(array, verbose=0)[0]
    indice = int(np.argmax(previsoes))

    if indice >= len(CLASSES_CNN):
        raise HTTPException(
            status_code=500,
            detail="A quantidade de classes não corresponde ao modelo CNN.",
        )

    return {
        "arquivo": arquivo.filename,
        "classe_prevista": CLASSES_CNN[indice],
        "confianca": round(float(previsoes[indice]), 4),
    }


@app.post("/detectar-fruto")
async def detectar_fruto(
    arquivo: UploadFile = File(...),
    modelo: str = Query(
        default="v11",
        pattern="^(v8|v9|v11)$",
        description="Versão do modelo YOLO: v8, v9 ou v11.",
    ),
):
    """Detecta maçãs e tomates usando a versão YOLO selecionada."""
    imagem = await ler_imagem(arquivo)

    rede = modelos_yolo[modelo]
    resultados = rede.predict(source=np.asarray(imagem), verbose=False)

    deteccoes = []

    for resultado in resultados:
        nomes = resultado.names

        if resultado.boxes is None:
            continue

        for caixa in resultado.boxes:
            classe_id = int(caixa.cls[0].item())
            confianca = float(caixa.conf[0].item())
            x1, y1, x2, y2 = caixa.xyxy[0].tolist()

            deteccoes.append(
                {
                    "classe_id": classe_id,
                    "classe": nomes[classe_id],
                    "confianca": round(confianca, 4),
                    "coordenadas": {
                        "x1": round(float(x1), 2),
                        "y1": round(float(y1), 2),
                        "x2": round(float(x2), 2),
                        "y2": round(float(y2), 2),
                    },
                }
            )

    return {
        "arquivo": arquivo.filename,
        "modelo": modelo,
        "quantidade_deteccoes": len(deteccoes),
        "deteccoes": deteccoes,
    }
