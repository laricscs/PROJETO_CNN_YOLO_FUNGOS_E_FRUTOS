
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


# O arquivo está em src/; parents[3] retorna a raiz do projeto
RAIZ_PROJETO = Path(__file__).resolve().parents[3]

# Arquivo de configuração do dataset de frutos
DATA_YAML = RAIZ_PROJETO / "datasets" / "frutos" / "data.yaml"

# Caminhos dos pesos dos três modelos
MODELOS = {
    "YOLOv8": (
        RAIZ_PROJETO / "models" / "yolo"
        / "v8_apple_and_tomato" / "weights" / "best.pt"
    ),
    "YOLOv9": (
        RAIZ_PROJETO / "models" / "yolo"
        / "v9_apple_and_tomato" / "weights" / "best.pt"
    ),
    "YOLO11": (
        RAIZ_PROJETO / "models" / "yolo"
        / "v11_apple_and_tomato" / "weights" / "best.pt"
    ),
}

# Diretório para salvar métricas, gráficos e resultados
PASTA_RESULTADOS = (
    RAIZ_PROJETO / "resultados" / "avaliacao_yolo"
)
PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

print("Raiz do projeto:", RAIZ_PROJETO)
print("Configuração do dataset:", DATA_YAML)
print("Pasta dos resultados:", PASTA_RESULTADOS)



# Pasta para armazenar as métricas e os gráficos
PASTA_RESULTADOS = RAIZ_PROJETO / "resultados" / "avaliacao_yolo"
PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)


def avaliar_modelos():
    """Avalia os pesos disponíveis usando o conjunto de teste."""

    # Interrompe a execução se a configuração do dataset não existir
    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"Arquivo data.yaml não encontrado: {DATA_YAML}"
        )

    resultados = []

    # Avalia cada arquitetura separadamente
    for nome, caminho_pesos in MODELOS.items():

        if not caminho_pesos.is_file():
            print(f"\n{nome}: pesos não encontrados: {caminho_pesos}")
            continue

        print(f"\nAvaliando {nome}...")

        # Carrega os pesos treinados no Colab
        modelo = YOLO(str(caminho_pesos))

        # Calcula métricas utilizando o conjunto reservado para teste
        metricas = modelo.val(
            data=str(DATA_YAML),
            split="test",
            imgsz=640,
            plots=True,
            project=str(PASTA_RESULTADOS),
            name=nome.lower(),
            exist_ok=True,
        )

        # Armazena as métricas para comparar os modelos
        resultados.append({
            "Modelo": nome,
            "Precisão": metricas.box.mp,
            "Recall": metricas.box.mr,
            "mAP@50": metricas.box.map50,
            "mAP@50-95": metricas.box.map,
        })

    # Salva a tabela apenas se algum modelo foi avaliado
    if resultados:
        tabela = pd.DataFrame(resultados)

        print("\n=== COMPARAÇÃO DOS MODELOS ===")
        print(tabela.round(4).to_string(index=False))

        arquivo_csv = PASTA_RESULTADOS / "comparacao_modelos.csv"
        tabela.to_csv(arquivo_csv, index=False, encoding="utf-8-sig")

        print(f"\nResultados salvos em: {arquivo_csv}")
    else:
        print("\nNenhum modelo disponível para avaliação.")


if __name__ == "__main__":
    avaliar_modelos()
