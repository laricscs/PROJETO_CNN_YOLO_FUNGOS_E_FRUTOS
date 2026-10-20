# AgroVision IA — Classificação de Folhas e Detecção de Frutos

> Projeto acadêmico de visão computacional para agricultura de precisão, desenvolvido como parte da Situação de Aprendizagem — Desenvolvimento de IA para Análise Preditiva (Módulo 2).

## 1. Sobre o projeto

O AgroVision IA tem como objetivo desenvolver uma API capaz de analisar imagens relacionadas à saúde de plantas e à identificação de frutos, utilizando técnicas de Deep Learning e Visão Computacional.

A proposta é integrar dois modelos de inteligência artificial em um sistema acessível por meio de uma API REST, permitindo o envio de imagens e o retorno de resultados estruturados em JSON.

O projeto está em desenvolvimento. As métricas, os resultados experimentais e os exemplos reais de inferência serão documentados após a implementação e validação dos modelos.

## 2. Problemas que o sistema pretende resolver

### 2.1 Classificação da saúde de folhas com CNN

A primeira funcionalidade consiste em desenvolver uma Rede Neural Convolucional (CNN) utilizando TensorFlow/Keras para classificar imagens de folhas em categorias relacionadas à sua condição fitossanitária.

O treinamento será realizado com imagens do dataset PlantVillage, contemplando folhas saudáveis e folhas com doenças, conforme as classes selecionadas para o experimento.

A solução deverá incluir preparação dos dados, análise exploratória, Data Augmentation, treinamento, validação e avaliação por métricas de classificação.

### 2.2 Detecção de frutos com YOLO

A segunda funcionalidade consiste em treinar e comparar modelos da família YOLO para localizar frutos em imagens agrícolas.

Foram realizados experimentos com YOLOv8, YOLOv9 e YOLO11, utilizando pesos pré-treinados e fine-tuning em um dataset público de detecção de maçãs e tomates, com imagens anotadas por caixas delimitadoras (*bounding boxes*).

Os modelos foram avaliados no conjunto de teste, utilizando métricas de precisão (*Precision*), revocação (*Recall*), mAP@50 e mAP@50-95. Os resultados permitem comparar o desempenho dos modelos na localização e identificação dos frutos.

A avaliação inicial foi concluída. A análise visual das predições, a investigação de falsos positivos e falsos negativos e a integração do modelo selecionado à API permanecem como próximas etapas.

## 3. Tecnologias previstas

| Tecnologia | Finalidade |
|---|---|
| Python | Linguagem principal do projeto |
| TensorFlow/Keras | Construção e treinamento da CNN |
| Ultralytics YOLO | Treinamento e inferência dos modelos de detecção |
| FastAPI | Desenvolvimento da API REST |
| OpenCV | Leitura, processamento e visualização de imagens |
| NumPy e Pandas | Manipulação e análise dos dados |
| Matplotlib | Visualização de distribuições e métricas |
| Git e GitHub | Controle de versão e gerenciamento do código |
| Docker | Preparação da aplicação para execução conteinerizada |
| Postman / Swagger | Testes dos endpoints da API |

## 4. Datasets

### 4.1 PlantVillage — classificação de folhas

- Fonte: [PlantVillage Dataset — Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
- Utilização: treinamento e avaliação da CNN de classificação de folhas.
- Organização prevista: separação dos dados em conjuntos de treinamento, validação e teste, respeitando a distribuição das classes.

### 4.2 Dataset de detecção de frutos

- **Fonte:** [Apple and Tomato Detection — Roboflow Universe](https://universe.roboflow.com/workshop-qdwaw/apple-and-tomato-detection1/dataset/1)
- **Utilização:** treinamento e avaliação dos modelos YOLOv8, YOLOv9 e YOLO11.
- **Classes:** maçã (*Apple*) e tomate (*Tomato*).
- **Formato:** anotações para detecção de objetos com caixas delimitadoras, no formato compatível com YOLO.
- **Divisão dos dados:** treinamento, validação e teste, conforme a configuração do dataset utilizado.

Os experimentos foram realizados com 40 épocas de treinamento e tamanho de imagem de 640 × 640 pixels. A avaliação comparativa foi executada sobre o conjunto de teste.

**Reprodutibilidade:** os arquivos do dataset e os pesos treinados são mantidos localmente e não devem ser incluídos automaticamente no versionamento Git. Para reproduzir os experimentos, será necessário obter a mesma versão do dataset e disponibilizar os respectivos pesos dos modelos.


## 5. Escopo funcional da API

A aplicação será desenvolvida com FastAPI e deverá disponibilizar os seguintes endpoints:

### `POST /classificar-folha`

Recebe uma imagem de folha e realiza a classificação utilizando a CNN treinada.

A resposta deverá apresentar a classe prevista e, quando implementado, o nível de confiança associado à predição.

### `POST /detectar-fruto?modelo=v8`

Recebe uma imagem e um parâmetro que permite selecionar a versão do modelo YOLO utilizado na inferência.

Valores previstos para o parâmetro `modelo`:

- `v8` — YOLOv8.
- `v9` — YOLOv9.
- `v11` — YOLOv11.

A resposta deverá conter as detecções identificadas, incluindo classes, confiança e coordenadas das caixas delimitadoras.

Os contratos definitivos das respostas serão documentados após a implementação dos endpoints.

## 6. Estrutura do projeto

```text
Projeto_de_Classificação_e_Detecção/
├── app/                         # API e lógica de inferência
├── datasets/
│   └── frutos/                  # Dataset local para avaliação
├── docs/                        # Documentação do projeto
├── notebooks/
│   └── yolo_deteccao/
│       └── src/
│           └── avaliacao_yolo.py # Avaliação e comparação dos modelos
├── tests/                       # Testes automatizados
├── models/
│   └── yolo/
│       ├── v8_apple_and_tomato/
│       ├── v9_apple_and_tomato/
│       └── v11_apple_and_tomato/
├── resultados/
│   └── avaliacao_yolo/          # Métricas e resultados experimentais
├── .gitignore
├── README.md
└── requirements.txt
```

A estrutura representa a organização atual e poderá ser ajustada conforme o desenvolvimento da aplicação.

Os pesos treinados, os datasets e outros arquivos volumosos devem permanecer fora do versionamento Git convencional, salvo se houver uma estratégia específica de armazenamento. Os resultados tabulares e a documentação dos experimentos poderão ser versionados.

A estrutura poderá ser ajustada conforme a implementação. Os pesos treinados e os arquivos dos datasets não serão incluídos automaticamente no repositório Git.

## 7. Instalação e execução

Esta seção é provisória e será completada após a configuração do ambiente e a implementação da API.

### Pré-requisitos previstos

- Python em versão compatível com as bibliotecas selecionadas.
- Git.
- Ambiente virtual Python.
- Dependências registradas em `requirements.txt`.

### Preparação do ambiente

No diretório raiz do projeto, crie e ative um ambiente virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Após a definição das dependências, instale os pacotes:

```powershell
pip install -r requirements.txt
```

### Inicialização da API

O comando definitivo será registrado após a implementação da aplicação FastAPI. A execução local deverá disponibilizar a documentação interativa em `/docs`, permitindo testar os endpoints pelo Swagger.

### Treinamento dos modelos

Os comandos para executar os notebooks, treinar a CNN, treinar os modelos YOLO e carregar os pesos na API serão adicionados após a implementação e validação do fluxo de treinamento.

## 8. Avaliação dos modelos

### 8.1 CNN — classificação de folhas

A avaliação da CNN será documentada após o treinamento e a validação do modelo de classificação de folhas.

| Métrica | Resultado |
|---|---|
| Acurácia | Pendente |
| Precisão | Pendente |
| Recall | Pendente |
| Loss de treinamento e validação | Pendente |

Também serão documentados o balanceamento das classes, a matriz de confusão, a análise de erros e as limitações observadas durante a avaliação.

### 8.2 YOLO — detecção de frutos

Os modelos YOLOv8, YOLOv9 e YOLO11 foram avaliados no conjunto de teste do dataset Apple and Tomato Detection. Foram utilizadas as métricas de precisão, recall, mAP@50 e mAP@50-95.

| Modelo | Precisão | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| YOLOv8 | 81,90% | 86,67% | 89,85% | 60,75% |
| YOLOv9 | 82,27% | 79,81% | 87,37% | 59,33% |
| YOLO11 | **83,67%** | **87,80%** | **93,37%** | **63,16%** |

#### Análise dos resultados

Na avaliação inicial, o YOLO11 apresentou os melhores resultados nas quatro métricas analisadas. Alcançou precisão de 83,67%, recall de 87,80%, mAP@50 de 93,37% e mAP@50-95 de 63,16%.

O YOLOv8 apresentou recall de 86,67%, enquanto o YOLOv9 obteve 79,81%. Isso indica que, neste experimento, o YOLOv8 identificou uma proporção maior dos objetos anotados do que o YOLOv9.

O resultado do YOLO11 o torna o principal candidato para a próxima etapa do projeto. Entretanto, a escolha definitiva também deverá considerar a inspeção visual das detecções, os falsos positivos e falsos negativos, o tempo de inferência e o tamanho dos pesos.

**Observação:** os valores representam os resultados do experimento realizado e não garantem o mesmo desempenho em imagens agrícolas de outros cenários. A comparação visual e a análise de erros ainda são necessárias para complementar a avaliação quantitativa.

### 8.3 Matriz de confusão do YOLO11

A matriz de confusão permite analisar os acertos e erros do modelo YOLO11 na detecção e classificação das classes `Apple` e `Tomato`.

![Matriz de confusão do YOLO11](resultados/avaliacao_yolo/yolo11/confusion_matrix.png)

A matriz apresenta 59 acertos de `Apple` e 305 acertos de `Tomato`. Foram observados 12 casos de tomates classificados incorretamente como maçãs, além de 4 casos de `Apple` e 88 casos de `Tomato` não detectados. Também foram registradas 5 detecções falsas de `Apple` e 16 de `Tomato`.

Os resultados indicam que o modelo apresentou mais dificuldades na detecção de tomates, principalmente pelos casos não detectados. Essa análise complementa as métricas gerais e ajuda a identificar oportunidades de melhoria.


## 9. Exemplos de respostas da API

Os exemplos reais serão adicionados após os testes dos endpoints.

### Classificação de folhas

A resposta deverá informar a classe prevista e os campos de confiança definidos na implementação.

### Detecção de frutos

A resposta deverá informar as classes detectadas, os níveis de confiança e as coordenadas das caixas delimitadoras.


## 10. Planejamento e acompanhamento

O desenvolvimento será organizado com metodologia Kanban no Trello e controle de versão no GitHub.

- **Trello:** [Quadro do projeto](https://trello.com/invite/b/6ad657f321bb33cef062d616/ATTI70f440e61bfbb9fdcab7dabd009cc3a152684ED7/projeto-avaliativo-modulo-2)
- **GitHub:** [Repositório do projeto](https://github.com/laricscs/PROJETO_CNN_YOLO_FUNGOS_E_FRUTOS.git)

O fluxo de desenvolvimento utilizará a branch `develop` para integração das funcionalidades e branches específicas para cada tarefa. A versão final validada será integrada à branch `main`.

## 11. Status do projeto

**Fase atual:** desenvolvimento e experimentação dos modelos de visão computacional.

### Concluído

- [x] Organização inicial do repositório e do planejamento no Trello.
- [x] Seleção do dataset público de detecção de maçãs e tomates.
- [x] Treinamento experimental dos modelos YOLOv8, YOLOv9 e YOLO11.
- [x] Organização local dos pesos dos modelos treinados.
- [x] Implementação do script de avaliação comparativa.
- [x] Avaliação dos três modelos no conjunto de teste.
- [x] Registro das métricas em tabela e exportação dos resultados para CSV.

### Em andamento ou planejado

- [x] Análise visual das predições dos três modelos.
- [ ] Investigação de falsos positivos e falsos negativos.
- [ ] Comparação de tempo de inferência e tamanho dos modelos.
- [ ] Preparação e treinamento da CNN para classificação de folhas.
- [ ] Implementação dos endpoints da API com FastAPI.
- [ ] Testes automatizados e validação da aplicação.
- [ ] Documentação de exemplos reais de requisições e respostas.
- [ ] Avaliação da possibilidade de execução conteinerizada com Docker.

O desenvolvimento é acompanhado por meio do Trello e do GitHub. As métricas e conclusões serão atualizadas conforme novos experimentos forem executados e validados.
