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

A detecção utilizará modelos pré-treinados com fine-tuning em um dataset público de detecção de frutos, com imagens anotadas por caixas delimitadoras (*bounding boxes*).

Serão avaliadas as versões YOLOv8, YOLOv9 e YOLOv11, considerando métricas de detecção, como mAP, e a análise de falsos positivos e falsos negativos.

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

- Fonte: [Roboflow Universe — datasets de detecção de maçãs](https://universe.roboflow.com/search?p=1&q=class%3Aapple)
- Utilização prevista: treinamento e avaliação dos modelos YOLO.
- Dataset e versão efetivamente utilizados: a registrar após a confirmação da fonte e do download definitivo.

A versão, as classes, o formato das anotações e a divisão entre treinamento, validação e teste serão documentados após a organização do dataset selecionado.

**Observação:** os arquivos de imagens e outros dados volumosos serão mantidos fora do versionamento Git convencional. As instruções para obter e organizar os datasets serão documentadas para facilitar a reprodução dos experimentos.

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

## 6. Estrutura inicial do projeto

```text
Projeto_de_Classificação_e_Detecção/
├── app/                 # API e lógica de inferência
├── datasets/            # Dados locais de treinamento
├── docs/                # Documentação do projeto
├── notebooks/           # EDA, experimentos e treinamento
├── tests/               # Testes automatizados
├── models/               # Modelos e pesos, conforme organização final
├── .gitignore
├── README.md
└── requirements.txt     # Dependências a definir
```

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

Os resultados serão preenchidos após a realização dos experimentos.

### CNN — classificação de folhas

| Métrica | Resultado |
|---|---|
| Acurácia | A preencher |
| Precisão | A preencher |
| Recall | A preencher |
| Loss de treinamento e validação | A preencher |

Também serão documentados o balanceamento das classes, a análise de erros e as limitações observadas durante a avaliação.

### YOLO — detecção de frutos

| Modelo | mAP | Precisão | Recall |
|---|---|---|---|
| YOLOv8 | A preencher | A preencher | A preencher |
| YOLOv9 | A preencher | A preencher | A preencher |
| YOLOv11 | A preencher | A preencher | A preencher |

As métricas serão obtidas durante a avaliação dos modelos, e não serão estimadas ou preenchidas antecipadamente.

## 9. Exemplos de respostas da API

Os exemplos reais serão adicionados após os testes dos endpoints.

### Classificação de folhas

A resposta deverá informar a classe prevista e os campos de confiança definidos na implementação.

### Detecção de frutos

A resposta deverá informar as classes detectadas, os níveis de confiança e as coordenadas das caixas delimitadoras.

## 10. Limitações previstas

- O desempenho dos modelos dependerá da qualidade, diversidade e distribuição dos datasets utilizados.
- Imagens capturadas em condições controladas podem não representar adequadamente cenários agrícolas reais, com variações de iluminação, oclusão, fundo e ângulo.
- Os resultados de classificação não substituem uma avaliação agronômica especializada.
- O desempenho da detecção de frutos deverá ser avaliado em imagens que representem as condições de uso pretendidas.
- A comparação entre versões do YOLO deverá considerar as mesmas condições experimentais sempre que possível.

## 11. Melhorias futuras

- Ampliar a diversidade de imagens para aproximar os dados das condições reais de campo.
- Melhorar o tratamento de erros e a validação das requisições da API.
- Adicionar testes automatizados para os endpoints.
- Avaliar otimizações de desempenho e consumo de memória.
- Implementar monitoramento e documentação de experimentos.
- Publicar uma versão demonstrativa após validar os requisitos de execução e implantação.

## 12. Planejamento e acompanhamento

O desenvolvimento será organizado com metodologia Kanban no Trello e controle de versão no GitHub.

- **Trello:** [Inserir link público do quadro]
- **GitHub:** [Inserir link do repositório privado]

O fluxo de desenvolvimento utilizará a branch `develop` para integração das funcionalidades e branches específicas para cada tarefa. A versão final validada será integrada à branch `main`.

## 13. Status do projeto

**Fase atual:** preparação e organização inicial.

Os modelos, a API, as métricas, os testes e o deploy serão documentados conforme forem efetivamente implementados e validados.
