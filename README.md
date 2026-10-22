# AgroVision IA — Classificação de Folhas e Detecção de Frutos

> Projeto acadêmico de visão computacional para agricultura de precisão, desenvolvido como parte da Situação de Aprendizagem — Desenvolvimento de IA para Análise Preditiva (Módulo 2).

## 1. Sobre o projeto

O **AgroVision IA** é um projeto de inteligência artificial aplicado à agricultura de precisão. Seu objetivo é desenvolver uma API REST capaz de analisar imagens de folhas e frutos por meio de técnicas de Deep Learning e Visão Computacional.

A solução integra dois tipos de modelos:

- **CNN (Rede Neural Convolucional):** classifica imagens de folhas em 15 categorias relacionadas à saúde de plantas e à presença de doenças.
- **YOLO:** detecta e localiza maçãs e tomates em imagens agrícolas, com possibilidade de selecionar entre os modelos YOLOv8, YOLOv9 e YOLO11.

A API foi desenvolvida com FastAPI, recebe imagens por upload, executa a inferência utilizando os modelos treinados e retorna os resultados em formato JSON.

O projeto contempla análise exploratória dos dados, pré-processamento, treinamento, avaliação quantitativa, visualização de resultados e integração dos modelos a uma aplicação acessível por requisições HTTP.

## 2. Problemas abordados

### 2.1 Classificação da saúde de folhas com CNN

A primeira funcionalidade utiliza uma Rede Neural Convolucional desenvolvida com TensorFlow/Keras para classificar imagens de folhas em categorias relacionadas à sua condição fitossanitária.

O experimento utiliza o dataset PlantVillage, com 20.638 imagens distribuídas em 15 classes de folhas saudáveis e folhas com doenças de pimentão, batata e tomate.

O processo experimental inclui:

- Análise exploratória e visualização da distribuição das classes.
- Divisão estratificada em conjuntos de treinamento, validação e teste.
- Redimensionamento e normalização das imagens.
- Aumento de dados (*Data Augmentation*).
- Construção e treinamento da CNN.
- Avaliação com métricas de classificação e matriz de confusão.
- Integração do modelo ao endpoint `POST /classificar-folha`.

A API retorna a classe prevista e a respectiva pontuação de confiança.

### 2.2 Detecção de frutos com YOLO

A segunda funcionalidade utiliza modelos da família YOLO para identificar e localizar maçãs e tomates em imagens agrícolas.

Foram realizados experimentos com YOLOv8, YOLOv9 e YOLO11, utilizando ajuste fino (*fine-tuning*) em um dataset público de detecção de frutos com anotações por caixas delimitadoras (*bounding boxes*).

Os modelos foram avaliados por meio de precisão (*Precision*), revocação (*Recall*), mAP@50 e mAP@50-95.

O YOLO11 apresentou os melhores resultados gerais entre os três modelos avaliados e foi selecionado como principal candidato para utilização na API.

O endpoint `POST /detectar-fruto` permite selecionar a versão do modelo e retorna as classes detectadas, as pontuações de confiança e as coordenadas das caixas delimitadoras.

## 3. Tecnologias utilizadas

| Tecnologia | Finalidade |
|---|---|
| Python | Linguagem principal |
| TensorFlow/Keras | Construção, treinamento e inferência da CNN |
| Ultralytics YOLO | Treinamento e inferência dos modelos de detecção |
| FastAPI | Desenvolvimento da API REST |
| Uvicorn | Execução do servidor ASGI |
| Pillow (PIL) | Leitura, conversão e redimensionamento de imagens |
| NumPy | Manipulação de matrizes e dados numéricos |
| Pandas | Manipulação e análise de dados |
| Matplotlib | Visualização de distribuições e métricas |
| Scikit-learn | Divisão dos dados e avaliação da classificação |
| Jupyter Notebook | Desenvolvimento dos experimentos da CNN |
| Git e GitHub | Controle de versão e hospedagem do código |
| Swagger UI | Documentação interativa e testes da API |

## 4. Datasets

### 4.1 PlantVillage — classificação de folhas

- **Fonte:** [PlantVillage Dataset — Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
- **Utilização:** treinamento e avaliação da CNN.
- **Classes:** 15 categorias relacionadas à saúde de folhas de pimentão, batata e tomate.
- **Total:** 20.638 imagens.
- **Pré-processamento:** redimensionamento para 128 × 128 pixels, conversão para RGB e normalização dos pixels para o intervalo de 0 a 1.
- **Aumento de dados:** inversão horizontal, rotação e zoom aleatórios durante o treinamento.
- **Divisão:** conjuntos de treinamento, validação e teste, com estratificação por classe.

A distribuição dos dados foi organizada da seguinte forma:

| Conjunto | Quantidade de imagens | Proporção |
|---|---:|---:|
| Treinamento | 14.446 | 70% |
| Validação | 3.096 | 15% |
| Teste | 3.096 | 15% |
| **Total** | **20.638** | **100%** |

**Distribuição das classes**

![Distribuição das classes do PlantVillage](resultados/classificacao_folhas/distribuicao_classes.png)

**Amostras do dataset**

![Amostras de imagens do PlantVillage](resultados/classificacao_folhas/amostras_plantvillage.png)

### 4.2 Dataset de detecção de frutos

- **Fonte:** [Apple and Tomato Detection — Roboflow Universe](https://universe.roboflow.com/workshop-qdwaw/apple-and-tomato-detection1/dataset/1)
- **Utilização:** treinamento e avaliação dos modelos YOLOv8, YOLOv9 e YOLO11.
- **Classes:** `Apple` e `Tomato`.
- **Formato:** anotações de detecção de objetos com caixas delimitadoras compatíveis com YOLO.
- **Divisão:** treinamento, validação e teste, conforme a configuração do dataset utilizado.

Os experimentos de detecção foram realizados com 40 épocas de treinamento e tamanho de imagem de 640 × 640 pixels.

**Reprodutibilidade:** para reproduzir os experimentos, é necessário obter as versões dos datasets utilizadas, configurar os caminhos locais e disponibilizar os pesos correspondentes aos modelos.

## 5. Funcionalidades da API

A API disponibiliza três rotas principais.

### 5.1 `GET /`

Verifica se a API está acessível e retorna informações básicas sobre o projeto, seu estado e os endpoints disponíveis.

### 5.2 `POST /classificar-folha`

Recebe uma imagem de folha e realiza a classificação utilizando a CNN treinada.

**Entrada:** arquivo de imagem enviado por upload.

**Processamento:**

1. Validação e leitura da imagem.
2. Conversão para RGB.
3. Redimensionamento para 128 × 128 pixels.
4. Normalização dos pixels.
5. Inferência com a CNN.
6. Identificação da classe com maior pontuação.

**Resposta:** nome do arquivo, classe prevista e confiança.

### 5.3 `POST /detectar-fruto`

Recebe uma imagem e realiza a detecção de frutos utilizando a versão YOLO selecionada.

O parâmetro `modelo` permite escolher entre as versões disponíveis:

| Valor | Modelo |
|---|---|
| `v8` | YOLOv8 |
| `v9` | YOLOv9 |
| `v11` | YOLO11 |

Se o parâmetro não for informado, a API utiliza `v11` como valor padrão.

**Exemplo de requisição:**

```http
POST /detectar-fruto?modelo=v11
```

**Entrada:** arquivo de imagem enviado por upload e parâmetro opcional `modelo`.

Cada detecção pode conter:

- Identificador e nome da classe.
- Pontuação de confiança.
- Coordenadas da caixa delimitadora: `x1`, `y1`, `x2` e `y2`.

As coordenadas são expressas em pixels, com origem no canto superior esquerdo da imagem.

### 5.4 Tratamento de imagens

Os endpoints verificam o tipo de arquivo recebido, tratam imagens vazias ou inválidas e convertem as imagens aceitas para RGB antes da inferência.

Os modelos são carregados durante a inicialização da aplicação, evitando o carregamento dos pesos a cada requisição.

## 6. Estrutura do projeto

```text
Projeto_de_Classificação_e_Detecção/
├── app/
│   ├── __init__.py
│   └── main.py
├── datasets/
│   └── plantvillage/
│       └── PlantVillage/
├── docs/
├── models/
│   └── yolo/
│       ├── v8_apple_and_tomato/
│       │   └── weights/
│       │       ├── best.pt
│       │       └── last.pt
│       ├── v9_apple_and_tomato/
│       │   └── weights/
│       │       ├── best.pt
│       │       └── last.pt
│       └── v11_apple_and_tomato/
│           └── weights/
│               ├── best.pt
│               └── last.pt
├── notebooks/
│   └── cnn_classificacao/
│       └── src/
│           ├── CNN_classificação_de_folhas_.ipynb
│           └── modelos/
│               └── classificacao_folhas/
│                   ├── cnn_plantvillage_final.keras
│                   └── cnn_plantvillage_melhor.keras
├── resultados/
│   ├── classificacao_folhas/
│   │   ├── distribuicao_classes.png
│   │   ├── distribuicao_classes.csv
│   │   ├── amostras_plantvillage.png
│   │   ├── curvas_treinamento.png
│   │   ├── matriz_confusao.png
│   │   ├── metricas_gerais.csv
│   │   └── relatorio_classificacao.csv
│   └── avaliacao_yolo/
│       └── yolo11/
│           └── confusion_matrix.png
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

**Observações sobre a estrutura:**

- `app/main.py`: implementação da API FastAPI.
- `notebooks/`: experimentos de classificação de folhas.
- `models/yolo/`: pesos dos modelos de detecção.
- `resultados/`: gráficos, matrizes de confusão e relatórios de avaliação.
- `datasets/`: dados utilizados nos experimentos, que podem estar excluídos do Git devido ao tamanho.
- `tests/`: diretório reservado para testes automatizados.
- `requirements.txt`: arquivo destinado à lista de dependências do projeto.

A CNN utilizada pela API é carregada de `notebooks/cnn_classificacao/src/modelos/classificacao_folhas/cnn_plantvillage_melhor.keras`. Os modelos YOLO são carregados dos respectivos arquivos `best.pt`.

Para executar a aplicação em outro ambiente, todos os arquivos de pesos necessários devem estar disponíveis nos caminhos esperados pelo código.

## 7. Instalação e execução

### 7.1 Pré-requisitos

- Python 3.12.
- Git.
- Ambiente virtual Python.
- Pesos dos modelos CNN e YOLO disponíveis nos caminhos esperados.

### 7.2 Clonar o repositório

```powershell
git clone https://github.com/laricscs/PROJETO_CNN_YOLO_FUNGOS_E_FRUTOS.git
cd PROJETO_CNN_YOLO_FUNGOS_E_FRUTOS
```

### 7.3 Criar e ativar o ambiente virtual

No PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Se o comando `python` não apontar para uma instalação compatível, utilize o lançador do Python para selecionar a versão instalada.

### 7.4 Instalar as dependências

Instale as principais dependências da API:

```powershell
python -m pip install fastapi "uvicorn[standard]" python-multipart pillow numpy tensorflow ultralytics
```

O ambiente também pode precisar de bibliotecas utilizadas nos notebooks e scripts de avaliação, como Pandas, Matplotlib e Scikit-learn.

Se o arquivo `requirements.txt` estiver atualizado com todas as dependências necessárias, prefira instalar por meio dele:

```powershell
python -m pip install -r requirements.txt
```

### 7.5 Inicializar a API

Na raiz do projeto, execute:

```powershell
python -m uvicorn app.main:app --reload
```

Após a inicialização, a API estará disponível localmente:

- **API:** http://127.0.0.1:8000
- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc

Mantenha o terminal aberto enquanto utilizar a aplicação. Para interromper o servidor, pressione `Ctrl + C`.

### 7.6 Testar a API pelo Swagger

A documentação interativa permite testar os endpoints sem a necessidade de desenvolver um frontend.

**Classificação de folhas**

1. Acesse http://127.0.0.1:8000/docs.
2. Abra `POST /classificar-folha`.
3. Clique em **Try it out**.
4. Selecione uma imagem de folha no campo `arquivo`.
5. Clique em **Execute**.
6. Verifique o código HTTP e o JSON retornado.

**Detecção de frutos**

1. Abra `POST /detectar-fruto`.
2. Clique em **Try it out**.
3. Selecione `v8`, `v9` ou `v11` no parâmetro `modelo`.
4. Selecione uma imagem contendo maçãs e/ou tomates.
5. Clique em **Execute**.
6. Verifique a quantidade de detecções, as classes, as confianças e as coordenadas.

Os endpoints de classificação e detecção foram testados com sucesso no Swagger durante o desenvolvimento do projeto.

### 7.7 Reproduzir os experimentos

**CNN:** disponibilize o dataset PlantVillage, confira os caminhos locais no notebook Jupyter e execute as células na ordem definida. Os resultados da classificação são organizados em `resultados/classificacao_folhas/`.

**YOLO:** disponibilize o dataset de detecção e as configurações utilizadas nos experimentos. Os scripts de treinamento e avaliação devem apontar para os caminhos correspondentes dos dados e dos pesos.

A reprodução dos experimentos depende da disponibilidade das versões dos datasets, das configurações e das dependências utilizadas originalmente.

## 8. Avaliação dos modelos

### 8.1 CNN — classificação de folhas

A CNN foi avaliada em um conjunto de teste separado dos dados utilizados no treinamento e na validação.

A avaliação considera a acurácia geral e as métricas macro de precisão, recall e F1-score. As métricas macro calculam o desempenho por classe e depois realizam a média, atribuindo o mesmo peso a cada categoria.

**Resultados no conjunto de teste**

| Métrica | Resultado |
|---|---:|
| Acurácia (*Accuracy*) | **93,02%** |
| Precisão macro (*Macro Precision*) | **91,56%** |
| Recall macro (*Macro Recall*) | **89,88%** |
| F1-score macro (*Macro F1-score*) | **90,46%** |

A acurácia de 93,02% indica que aproximadamente 93 em cada 100 imagens do conjunto de teste foram classificadas corretamente.

O F1-score macro de 90,46% complementa a acurácia ao considerar o desempenho das 15 classes de maneira equilibrada, inclusive as classes com menor quantidade de imagens.

#### Curvas de treinamento

As curvas de acurácia e perda permitem acompanhar o comportamento do modelo durante as épocas de treinamento e comparar os resultados dos conjuntos de treinamento e validação.

![Curvas de treinamento da CNN](resultados/classificacao_folhas/curvas_treinamento.png)

#### Matriz de confusão

A matriz de confusão permite identificar as classes com maior quantidade de acertos e os principais erros de classificação.

![Matriz de confusão da CNN PlantVillage](resultados/classificacao_folhas/matriz_confusao.png)

#### Análise dos resultados

Entre os destaques do relatório por classe estão:

- **Tomato YellowLeaf Curl Virus:** F1-score de 98%.
- **Tomato healthy:** F1-score de 97%.
- **Tomato Bacterial spot:** F1-score de 96%.
- **Tomato mosaic virus:** F1-score de 96%.

As principais oportunidades de melhoria foram observadas nas seguintes classes:

- **Potato healthy:** recall de 52%, com 23 imagens no conjunto de teste.
- **Tomato Target Spot:** recall de 79%.
- **Potato Late blight:** recall de 83%.

A classe `Potato healthy` merece atenção por apresentar recall inferior ao das demais classes destacadas e uma quantidade relativamente pequena de imagens no conjunto de teste. A análise da matriz de confusão pode ajudar a identificar quais categorias foram confundidas com essa classe.

De forma geral, os resultados indicam que a CNN aprendeu padrões relevantes para distinguir as categorias do PlantVillage. Entretanto, o desempenho em imagens de campo pode ser diferente, pois as condições de iluminação, o fundo, o enquadramento e o estágio das doenças variam em situações reais.

**Arquivos de resultados da CNN**

| Arquivo | Conteúdo |
|---|---|
| `resultados/classificacao_folhas/metricas_gerais.csv` | Métricas gerais |
| `resultados/classificacao_folhas/relatorio_classificacao.csv` | Métricas por classe |
| `resultados/classificacao_folhas/distribuicao_classes.csv` | Distribuição das classes |
| `resultados/classificacao_folhas/distribuicao_classes.png` | Gráfico de distribuição |
| `resultados/classificacao_folhas/amostras_plantvillage.png` | Amostras do dataset |
| `resultados/classificacao_folhas/curvas_treinamento.png` | Curvas de treinamento |
| `resultados/classificacao_folhas/matriz_confusao.png` | Matriz de confusão |

### 8.2 YOLO — detecção de frutos

Os modelos YOLOv8, YOLOv9 e YOLO11 foram avaliados no conjunto de teste do dataset Apple and Tomato Detection.

| Modelo | Precisão | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| YOLOv8 | 81,90% | 86,67% | 89,85% | 60,75% |
| YOLOv9 | 82,27% | 79,81% | 87,37% | 59,33% |
| **YOLO11** | **83,67%** | **87,80%** | **93,37%** | **63,16%** |

#### Análise dos resultados

O YOLO11 apresentou os melhores resultados nas quatro métricas analisadas, alcançando precisão de 83,67%, recall de 87,80%, mAP@50 de 93,37% e mAP@50-95 de 63,16%.

O YOLOv8 apresentou recall de 86,67%, enquanto o YOLOv9 obteve 79,81%. Nesse experimento, o YOLOv8 identificou uma proporção maior dos objetos anotados do que o YOLOv9.

Considerando os resultados quantitativos, o YOLO11 foi selecionado como principal candidato para utilização na API, mantendo também a possibilidade de comparar as três versões por meio do parâmetro `modelo`.

Os resultados correspondem aos experimentos realizados e não garantem o mesmo desempenho em imagens agrícolas de outros cenários.

### 8.3 Matriz de confusão do YOLO11

A matriz de confusão auxilia na análise dos acertos e erros do modelo YOLO11 na detecção e classificação das classes `Apple` e `Tomato`.

![Matriz de confusão do YOLO11](resultados/avaliacao_yolo/yolo11/confusion_matrix.png)

Na matriz analisada, foram registrados:

- 59 acertos de `Apple`.
- 305 acertos de `Tomato`.
- 12 casos de tomates classificados incorretamente como maçãs.
- 4 casos de `Apple` não detectados.
- 88 casos de `Tomato` não detectados.
- 5 detecções falsas de `Apple`.
- 16 detecções falsas de `Tomato`.

Os resultados indicam dificuldades na detecção de parte dos tomates, especialmente pelos casos não detectados. Essa análise complementa as métricas gerais e ajuda a identificar oportunidades de melhoria.

## 9. Exemplos de respostas da API

Os exemplos abaixo ilustram o formato das respostas JSON. Os valores de confiança, as classes e as coordenadas são demonstrativos; as respostas efetivas dependem da imagem enviada e do modelo utilizado.

### 9.1 Classificação de folhas

```json
{
  "arquivo": "folha_tomate.jpg",
  "classe_prevista": "Tomato_healthy",
  "confianca": 0.9732
}
```

A resposta contém o nome do arquivo, a classe prevista e a pontuação de confiança associada à previsão.

### 9.2 Detecção de frutos

```json
{
  "arquivo": "frutos.jpg",
  "modelo": "v11",
  "quantidade_deteccoes": 1,
  "deteccoes": [
    {
      "classe_id": 1,
      "classe": "Tomato",
      "confianca": 0.9145,
      "coordenadas": {
        "x1": 120.5,
        "y1": 80.2,
        "x2": 280.8,
        "y2": 240.6
      }
    }
  ]
}
```

A lista `deteccoes` pode conter zero, uma ou várias detecções, conforme o resultado da inferência.

## 10. Planejamento e controle de versão

O desenvolvimento foi organizado com metodologia Kanban no Trello e controle de versão no GitHub.

- **Trello:** [Quadro do projeto](https://trello.com/invite/b/6ad657f321bb33cef062d616/ATTI70f440e61bfbb9fdcab7dabd009cc3a152684ED7/projeto-avaliativo-modulo-2)
- **GitHub:** [Repositório do projeto](https://github.com/laricscs/PROJETO_CNN_YOLO_FUNGOS_E_FRUTOS)

O fluxo de desenvolvimento utiliza a branch `develop` para integração das funcionalidades e branches específicas para tarefas de desenvolvimento. A branch `main` é destinada à versão consolidada do projeto.

## 11. Status final do projeto

**Status:** desenvolvimento das funcionalidades principais concluído e API validada manualmente pelo Swagger.

O projeto contempla a construção, o treinamento e a avaliação dos modelos de classificação e detecção, além da integração das inferências em uma API REST.

### Funcionalidades concluídas

- [x] Organização do repositório e do planejamento no Trello.
- [x] Seleção e preparação dos datasets de classificação e detecção.
- [x] Análise exploratória do PlantVillage.
- [x] Divisão estratificada do PlantVillage em treinamento, validação e teste.
- [x] Pré-processamento e aumento de dados para a CNN.
- [x] Construção e treinamento da CNN de classificação de folhas.
- [x] Avaliação da CNN com acurácia, precisão, recall e F1-score.
- [x] Geração da matriz de confusão da CNN.
- [x] Exportação das métricas gerais e do relatório por classe.
- [x] Salvamento dos modelos treinados da CNN.
- [x] Treinamento experimental dos modelos YOLOv8, YOLOv9 e YOLO11.
- [x] Avaliação comparativa dos três modelos YOLO.
- [x] Registro e análise das métricas de detecção.
- [x] Geração da matriz de confusão do YOLO11.
- [x] Implementação da aplicação FastAPI.
- [x] Implementação do endpoint `GET /`.
- [x] Implementação do endpoint `POST /classificar-folha`.
- [x] Implementação do endpoint `POST /detectar-fruto`.
- [x] Integração dos modelos CNN e YOLO à API.
- [x] Carregamento dos modelos na inicialização da aplicação.
- [x] Inicialização local da API com Uvicorn.
- [x] Teste do endpoint de classificação pelo Swagger.
- [x] Teste do endpoint de detecção pelo Swagger.
- [x] Documentação das funcionalidades, instruções de execução e resultados no README.


## 12. Considerações finais

O AgroVision IA demonstra a aplicação de técnicas de Deep Learning para dois problemas relacionados à agricultura: a classificação de folhas e a detecção de frutos.

Os resultados experimentais indicam bom desempenho geral da CNN no conjunto de teste do PlantVillage e resultados competitivos dos modelos YOLO, com destaque para o YOLO11 nas métricas avaliadas.

A API permite acessar as funcionalidades dos modelos por meio de requisições HTTP, facilitando sua utilização e integração com outras aplicações.

Conclui-se que o projeto atingiu seu objetivo principal de desenvolver e integrar modelos de visão computacional em uma API para classificação de folhas e detecção de frutos, documentando os procedimentos, os resultados experimentais e as possibilidades de evolução da solução.