# AgroVision IA — Classificação de Folhas e Detecção de Frutos

> Projeto acadêmico de visão computacional para agricultura de precisão, desenvolvido como parte da Situação de Aprendizagem — Desenvolvimento de IA para Análise Preditiva (Módulo 2).

## 1. Sobre o projeto

O AgroVision IA tem como objetivo desenvolver uma API capaz de analisar imagens relacionadas à saúde de plantas e à identificação de frutos, utilizando técnicas de Deep Learning e Visão Computacional.

A proposta é integrar dois modelos de inteligência artificial em um sistema acessível por meio de uma API REST, permitindo o envio de imagens e o retorno de resultados estruturados em JSON.

O projeto contempla duas frentes experimentais: classificação de folhas por meio de uma Rede Neural Convolucional (CNN) e detecção de frutos utilizando modelos da família YOLO.

Os modelos já passaram por experimentos de treinamento e avaliação. A próxima etapa é integrar os modelos selecionados à API e validar o fluxo completo de inferência.

## 2. Problemas que o sistema pretende resolver

### 2.1 Classificação da saúde de folhas com CNN

A primeira funcionalidade consiste em utilizar uma Rede Neural Convolucional (CNN), desenvolvida com TensorFlow/Keras, para classificar imagens de folhas em categorias relacionadas à sua condição fitossanitária.

O experimento utiliza o dataset PlantVillage, com 15 classes de folhas saudáveis e folhas com doenças.

O fluxo experimental contempla análise exploratória dos dados, divisão estratificada em conjuntos de treinamento, validação e teste, pré-processamento das imagens, aumento de dados (*Data Augmentation*), treinamento e avaliação por métricas de classificação.

A CNN foi treinada a partir de uma arquitetura construída com camadas convolucionais, camadas de agrupamento (*MaxPooling*), camadas densas e regularização com *Dropout*.

### 2.2 Detecção de frutos com YOLO

A segunda funcionalidade consiste em localizar e identificar frutos em imagens agrícolas utilizando modelos da família YOLO.

Foram realizados experimentos com YOLOv8, YOLOv9 e YOLO11, utilizando pesos pré-treinados e ajuste fino (*fine-tuning*) em um dataset público de detecção de maçãs e tomates, com imagens anotadas por caixas delimitadoras (*bounding boxes*).

Os modelos foram avaliados no conjunto de teste utilizando métricas de precisão (*Precision*), revocação (*Recall*), mAP@50 e mAP@50-95.

O YOLO11 apresentou os melhores resultados gerais entre os três modelos avaliados e é o principal candidato para a integração à API. A inspeção visual das predições e a análise de erros complementam a avaliação quantitativa.

## 3. Tecnologias utilizadas e previstas

| Tecnologia | Finalidade |
|---|---|
| Python | Linguagem principal do projeto |
| TensorFlow/Keras | Construção e treinamento da CNN |
| Ultralytics YOLO | Treinamento e inferência dos modelos de detecção |
| FastAPI | Desenvolvimento da API REST |
| OpenCV | Leitura, processamento e visualização de imagens |
| NumPy e Pandas | Manipulação e análise dos dados |
| Matplotlib | Visualização de distribuições e métricas |
| Scikit-learn | Divisão dos dados e avaliação da classificação |
| Git e GitHub | Controle de versão e gerenciamento do código |
| Docker | Preparação da aplicação para execução conteinerizada |
| Postman / Swagger | Testes dos endpoints da API |

## 4. Datasets

### 4.1 PlantVillage — classificação de folhas

- **Fonte:** [PlantVillage Dataset — Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
- **Utilização:** treinamento e avaliação da CNN de classificação de folhas.
- **Classes:** 15 categorias relacionadas à saúde de folhas de pimentão, batata e tomate.
- **Total de imagens:** 20.638.
- **Pré-processamento:** redimensionamento para 128 × 128 pixels, conversão para três canais de cor e normalização dos pixels para o intervalo de 0 a 1.
- **Aumento de dados:** inversão horizontal, rotação e zoom aleatórios aplicados durante o treinamento.
- **Divisão:** treinamento, validação e teste, com estratificação por classe.

A distribuição dos dados foi organizada da seguinte forma:

| Conjunto | Quantidade de imagens | Proporção |
|---|---:|---:|
| Treinamento | 14.446 | 70% |
| Validação | 3.096 | 15% |
| Teste | 3.096 | 15% |
| **Total** | **20.638** | **100%** |

**Visualizações do dataset:**

![Distribuição das classes do PlantVillage](resultados/classificacao_folhas/distribuicao_classes.png)

![Amostras de imagens do PlantVillage](resultados/classificacao_folhas/amostras_plantvillage.png)

### 4.2 Dataset de detecção de frutos

- **Fonte:** [Apple and Tomato Detection — Roboflow Universe](https://universe.roboflow.com/workshop-qdwaw/apple-and-tomato-detection1/dataset/1)
- **Utilização:** treinamento e avaliação dos modelos YOLOv8, YOLOv9 e YOLO11.
- **Classes:** maçã (*Apple*) e tomate (*Tomato*).
- **Formato:** anotações para detecção de objetos com caixas delimitadoras, compatíveis com YOLO.
- **Divisão dos dados:** treinamento, validação e teste, conforme a configuração do dataset utilizado.

Os experimentos de detecção foram realizados com 40 épocas de treinamento e tamanho de imagem de 640 × 640 pixels.

**Reprodutibilidade:** os datasets e os pesos treinados são mantidos localmente e não devem ser incluídos automaticamente no versionamento Git. Para reproduzir os experimentos, será necessário obter a mesma versão dos dados e disponibilizar os respectivos pesos dos modelos.

## 5. Escopo funcional da API

A aplicação será desenvolvida com FastAPI e deverá disponibilizar os seguintes endpoints.

### `POST /classificar-folha`

Recebe uma imagem de folha e realiza a classificação utilizando a CNN treinada.

A resposta deverá apresentar a classe prevista e o nível de confiança associado à predição.

### `POST /detectar-fruto?modelo=v11`

Recebe uma imagem e um parâmetro que permite selecionar a versão do modelo YOLO utilizado na inferência.

Valores previstos para o parâmetro `modelo`:

- `v8` — YOLOv8.
- `v9` — YOLOv9.
- `v11` — YOLO11.

A resposta deverá conter as detecções identificadas, incluindo classes, confiança e coordenadas das caixas delimitadoras.

Os contratos definitivos das respostas serão documentados após a implementação e validação dos endpoints.

## 6. Estrutura do projeto

A estrutura abaixo representa a organização prevista para o repositório. Os diretórios podem variar conforme a organização efetiva dos arquivos locais.

```text
Projeto_de_Classificação_e_Detecção/
├── app/                              # API e lógica de inferência
├── datasets/                         # Datasets locais
├── docs/                             # Documentação do projeto
├── notebooks/
│   ├── cnn_classificacao/
│   │   └── src/                      # Notebook de classificação
│   └── yolo_deteccao/
│       └── src/
│           └── avaliacao_yolo.py     # Avaliação dos modelos YOLO
├── modelos/
│   └── classificacao_folhas/
│       └── cnn_plantvillage_melhor.keras
├── models/
│   └── yolo/
│       ├── v8_apple_and_tomato/
│       ├── v9_apple_and_tomato/
│       └── v11_apple_and_tomato/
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
├── tests/                            # Testes automatizados
├── .gitignore
├── README.md
└── requirements.txt
```

**Observação:** os nomes dos arquivos e diretórios apresentados devem corresponder aos arquivos efetivamente salvos no repositório. Os pesos treinados, datasets e outros arquivos volumosos devem permanecer fora do versionamento Git convencional, salvo quando houver uma estratégia específica de armazenamento.

Os resultados tabulares, gráficos de avaliação e documentação dos experimentos poderão ser versionados.

## 7. Instalação e execução

Esta seção será completada após a implementação e validação da API.

### Pré-requisitos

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

Instale as dependências:

```powershell
pip install -r requirements.txt
```

### Treinamento e avaliação da CNN

O experimento de classificação foi desenvolvido em notebook Jupyter, utilizando TensorFlow/Keras e Scikit-learn.

Para reproduzir o experimento, será necessário disponibilizar o dataset PlantVillage no ambiente local, ajustar o caminho do dataset no notebook e executar as células na ordem definida.

Os resultados experimentais são salvos no diretório:

```text
resultados/classificacao_folhas/
```

O modelo salvo em formato `.keras` poderá ser carregado posteriormente para avaliação ou integração à API.

### Treinamento e avaliação dos modelos YOLO

Os experimentos de detecção utilizam a biblioteca Ultralytics. O dataset e os pesos dos modelos devem estar disponíveis no ambiente antes da execução dos scripts correspondentes.

### Inicialização da API

O comando definitivo será documentado após a implementação da aplicação FastAPI. A execução local deverá disponibilizar a documentação interativa em `/docs`, permitindo testar os endpoints pelo Swagger.

## 8. Avaliação dos modelos

### 8.1 CNN — classificação de folhas

A CNN foi treinada e avaliada em um conjunto de teste separado dos dados utilizados no treinamento e na validação.

A avaliação considera a acurácia geral e as métricas macro de precisão, recall e F1-score. As métricas macro calculam o desempenho por classe e depois realizam a média, dando o mesmo peso a cada categoria.

#### Resultados no conjunto de teste

| Métrica | Resultado |
|---|---:|
| Acurácia (*Accuracy*) | **93,02%** |
| Precisão macro (*Macro Precision*) | **91,56%** |
| Recall macro (*Macro Recall*) | **89,88%** |
| F1-score macro (*Macro F1-score*) | **90,46%** |

A acurácia de 93,02% indica que aproximadamente 93 em cada 100 imagens do conjunto de teste foram classificadas corretamente.

O F1-score macro de 90,46% complementa a acurácia ao considerar o desempenho das 15 classes de maneira equilibrada, inclusive as classes com menos imagens.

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

- **Potato healthy:** recall de 52%, com apenas 23 imagens no conjunto de teste.
- **Tomato Target Spot:** recall de 79%.
- **Potato Late blight:** recall de 83%.

O resultado de *Potato healthy* merece atenção porque a classe possui poucas imagens, o que pode dificultar o aprendizado de padrões representativos. Esse fator não comprova, isoladamente, a causa dos erros, mas indica a importância de analisar a matriz de confusão e a distribuição das classes.

De forma geral, os resultados indicam que a CNN aprendeu padrões relevantes para distinguir as categorias do PlantVillage. Entretanto, o desempenho em imagens de campo pode ser diferente, pois as condições de iluminação, o fundo, o enquadramento e o estágio das doenças podem variar.

**Arquivos de resultados da CNN:**

- Métricas gerais: `resultados/classificacao_folhas/metricas_gerais.csv`
- Relatório por classe: `resultados/classificacao_folhas/relatorio_classificacao.csv`
- Distribuição das classes: `resultados/classificacao_folhas/distribuicao_classes.csv`
- Curvas de treinamento: `resultados/classificacao_folhas/curvas_treinamento.png`
- Matriz de confusão: `resultados/classificacao_folhas/matriz_confusao.png`

### 8.2 YOLO — detecção de frutos

Os modelos YOLOv8, YOLOv9 e YOLO11 foram avaliados no conjunto de teste do dataset Apple and Tomato Detection. Foram utilizadas as métricas de precisão, recall, mAP@50 e mAP@50-95.

| Modelo | Precisão | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| YOLOv8 | 81,90% | 86,67% | 89,85% | 60,75% |
| YOLOv9 | 82,27% | 79,81% | 87,37% | 59,33% |
| YOLO11 | **83,67%** | **87,80%** | **93,37%** | **63,16%** |

#### Análise dos resultados

Na avaliação inicial, o YOLO11 apresentou os melhores resultados nas quatro métricas analisadas, alcançando precisão de 83,67%, recall de 87,80%, mAP@50 de 93,37% e mAP@50-95 de 63,16%.

O YOLOv8 apresentou recall de 86,67%, enquanto o YOLOv9 obteve 79,81%. Nesse experimento, o YOLOv8 identificou uma proporção maior dos objetos anotados do que o YOLOv9.

O resultado do YOLO11 o torna o principal candidato para a próxima etapa do projeto. A escolha definitiva também deverá considerar a inspeção visual das detecções, os falsos positivos e falsos negativos, o tempo de inferência e o tamanho dos pesos.

**Observação:** os valores representam os resultados do experimento realizado e não garantem o mesmo desempenho em imagens agrícolas de outros cenários.

### 8.3 Matriz de confusão do YOLO11

A matriz de confusão permite analisar os acertos e erros do modelo YOLO11 na detecção e classificação das classes `Apple` e `Tomato`.

![Matriz de confusão do YOLO11](resultados/avaliacao_yolo/yolo11/confusion_matrix.png)

A matriz apresenta 59 acertos de `Apple` e 305 acertos de `Tomato`. Foram observados 12 casos de tomates classificados incorretamente como maçãs, além de 4 casos de `Apple` e 88 casos de `Tomato` não detectados. Também foram registradas 5 detecções falsas de `Apple` e 16 de `Tomato`.

Os resultados indicam que o modelo apresentou mais dificuldades na detecção de tomates, principalmente pelos casos não detectados. Essa análise complementa as métricas gerais e ajuda a identificar oportunidades de melhoria.

## 9. Exemplos de respostas da API

Os exemplos reais serão adicionados após a implementação e os testes dos endpoints.

### Classificação de folhas

A resposta deverá informar a classe prevista e o nível de confiança associado à predição.

### Detecção de frutos

A resposta deverá informar as classes detectadas, os níveis de confiança e as coordenadas das caixas delimitadoras.

## 10. Planejamento e acompanhamento

O desenvolvimento é organizado com metodologia Kanban no Trello e controle de versão no GitHub.

- **Trello:** [Quadro do projeto](https://trello.com/invite/b/6ad657f321bb33cef062d616/ATTI70f440e61bfbb9fdcab7dabd009cc3a152684ED7/projeto-avaliativo-modulo-2)
- **GitHub:** [Repositório do projeto](https://github.com/laricscs/PROJETO_CNN_YOLO_FUNGOS_E_FRUTOS.git)

O fluxo de desenvolvimento utiliza a branch `develop` para integração das funcionalidades e branches específicas para cada tarefa. A versão final validada será integrada à branch `main`.

## 11. Status do projeto

**Fase atual:** treinamento e avaliação experimental dos modelos de visão computacional, com integração à API ainda planejada.

### Concluído

- [x] Organização inicial do repositório e do planejamento no Trello.
- [x] Seleção do dataset público de detecção de maçãs e tomates.
- [x] Treinamento experimental dos modelos YOLOv8, YOLOv9 e YOLO11.
- [x] Organização local dos pesos dos modelos YOLO.
- [x] Implementação do script de avaliação comparativa.
- [x] Avaliação dos três modelos YOLO no conjunto de teste.
- [x] Registro das métricas dos modelos YOLO em tabela e arquivos CSV.
- [x] Análise visual das predições dos modelos YOLO.
- [x] Investigação de falsos positivos e falsos negativos dos modelos YOLO.
- [x] Comparação de tempo de inferência e tamanho dos modelos YOLO.
- [x] Análise exploratória do dataset PlantVillage.
- [x] Divisão estratificada do PlantVillage em treinamento, validação e teste.
- [x] Pré-processamento das imagens e criação dos datasets com TensorFlow.
- [x] Construção e treinamento da CNN para classificação de folhas.
- [x] Avaliação da CNN com acurácia, precisão, recall e F1-score.
- [x] Geração da matriz de confusão da CNN.
- [x] Salvamento do modelo treinado da CNN.
- [x] Exportação das métricas gerais e do relatório por classe da CNN.

### Em andamento ou planejado


- [ ] Implementar os endpoints da API com FastAPI.
- [ ] Integrar os modelos selecionados à API.
- [ ] Desenvolver testes automatizados e validar a aplicação.
- [ ] Documentar exemplos reais de requisições e respostas.
- [ ] Avaliar a possibilidade de execução conteinerizada com Docker.

O desenvolvimento é acompanhado por meio do Trello e do GitHub. As métricas e conclusões serão atualizadas conforme novos experimentos forem executados e validados.
