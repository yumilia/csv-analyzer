# 🤖 CSV Analyzer - Agente IA para Análise de Dados

> **Aplicação web inteligente com agente IA para análise completa de arquivos CSV**

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 📋 Sobre o Projeto

O **CSV Analyzer** é uma aplicação web desenvolvida em Python com Streamlit que utiliza um agente de IA para realizar análises avançadas de dados CSV. O sistema possui memória para armazenar análises e gerar conclusões inteligentes sobre os dados.

## ✨ Funcionalidades Principais

### 📊 **Análise de Dados Completa**
- ✅ Upload e visualização de arquivos CSV
- ✅ Análise de tipos de dados (numéricos vs categóricos)
- ✅ Detecção de valores nulos e inconsistências
- ✅ Estatísticas descritivas completas

### 🔍 **Detecção de Padrões**
- ✅ Identificação de outliers usando método IQR
- ✅ Clustering automático (K-means)
- ✅ Detecção de padrões temporais
- ✅ Análise de frequência de valores

### 🔗 **Análise de Relacionamentos**
- ✅ Matriz de correlação com heatmap
- ✅ Gráficos de dispersão interativos
- ✅ Análise de influência entre variáveis
- ✅ Identificação de dependências

### 🧠 **Agente IA com Memória**
- ✅ Sistema de perguntas e respostas inteligente
- ✅ Memória para armazenar análises realizadas
- ✅ Geração automática de conclusões
- ✅ Recomendações personalizadas
- ✅ Resumo executivo com métricas de qualidade

## 🚀 Como Executar

### Pré-requisitos
- Python 3.8 ou superior
- pip (gerenciador de pacotes Python)

### Instalação

1. **Clone ou baixe o projeto:**
```bash
git clone <url-do-repositorio>
cd csv-uploader-streamlit
```

2. **Instale as dependências:**
```bash
pip install -r requirements.txt
```

3. **Execute a aplicação:**
```bash
streamlit run app.py
```

4. **Acesse no navegador:**
```
http://localhost:8501
```

## 📱 Interface do Usuário

A aplicação possui **6 abas organizadas:**

### 📋 **1. Dados**
- Prévia do dataset carregado
- Informações básicas (linhas, colunas)
- Lista de todas as colunas

### 🤖 **2. Agente IA**
- Sistema de perguntas e respostas
- Sugestões de perguntas inteligentes
- Campo para perguntas personalizadas

### 📈 **3. Análise**
- Análise detalhada por coluna
- Estatísticas descritivas
- Detecção de padrões temporais

### 🔍 **4. Outliers**
- Detecção de valores atípicos
- Visualização com boxplots
- Análise de clustering

### 🔗 **5. Correlações**
- Matriz de correlação (heatmap)
- Gráficos de dispersão
- Análise de influência entre variáveis

### 🧠 **6. Conclusões**
- Conclusões automáticas do agente IA
- Recomendações personalizadas
- Resumo executivo com métricas

## 🤖 Perguntas que o Agente IA Responde

### 📊 **Análise Básica**
- "Quantas linhas tem o dataset?"
- "Quais são os tipos de dados?"
- "Há valores nulos nos dados?"

### 📈 **Estatísticas**
- "Qual o intervalo de cada variável?"
- "Mostre as medidas de tendência central"
- "Qual a variabilidade dos dados?"

### 🔍 **Padrões e Anomalias**
- "Há outliers nos dados?"
- "Existem agrupamentos nos dados?"
- "Quais os valores mais frequentes?"

### 🔗 **Relacionamentos**
- "Como as variáveis estão correlacionadas?"
- "Quais variáveis têm maior influência?"
- "Existem padrões temporais?"

### 🧠 **Conclusões Inteligentes**
- "Quais são suas conclusões sobre os dados?"
- "Que recomendações você tem?"

## 🛠️ Tecnologias Utilizadas

- **[Streamlit](https://streamlit.io/)** - Framework web para Python
- **[Pandas](https://pandas.pydata.org/)** - Manipulação de dados
- **[NumPy](https://numpy.org/)** - Computação numérica
- **[Matplotlib](https://matplotlib.org/)** - Visualização de dados
- **[Seaborn](https://seaborn.pydata.org/)** - Visualização estatística
- **[Scikit-learn](https://scikit-learn.org/)** - Machine Learning
- **[SciPy](https://scipy.org/)** - Computação científica

## 📦 Dependências

### Bibliotecas Necessárias:

```txt
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.20.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn>=1.0.0
scipy>=1.7.0
```

### Instalação das Bibliotecas:

```bash
# Instalar todas de uma vez
pip install streamlit pandas numpy matplotlib seaborn scikit-learn scipy

# Ou instalar individualmente
pip install streamlit
pip install pandas
pip install numpy
pip install matplotlib
pip install seaborn
pip install scikit-learn
pip install scipy
```

### Verificar Instalação:

```python
# Teste rápido das importações
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from scipy import stats
print("Todas as bibliotecas instaladas com sucesso!")
```

## 💡 Exemplos de Uso

### 1. **Upload de Dados**
- Faça upload de um arquivo CSV
- Visualize a prévia dos dados na aba "Dados"

### 2. **Análise Interativa**
- Vá para a aba "Agente IA"
- Clique em "Quais são suas conclusões sobre os dados?"
- Explore outras perguntas sugeridas

### 3. **Análise Visual**
- Explore as abas "Outliers" e "Correlações"
- Visualize gráficos interativos
- Analise padrões nos dados

### 4. **Conclusões Finais**
- Acesse a aba "Conclusões"
- Clique em "Gerar Conclusões Atualizadas"
- Veja o resumo executivo completo

## 🎯 Casos de Uso

- **Análise Exploratória de Dados (EDA)**
- **Detecção de Qualidade de Dados**
- **Identificação de Padrões e Anomalias**
- **Análise de Correlações**
- **Preparação de Dados para ML**
- **Relatórios Automáticos**

## 🔧 Personalização

O agente IA pode ser facilmente estendido:

- Adicione novas perguntas na função `answer_question()`
- Implemente novos tipos de análise
- Customize as conclusões na classe `AgentMemory`
- Adicione novos gráficos e visualizações

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo `LICENSE` para mais detalhes.

## 🤝 Contribuições

Contribuições são bem-vindas! Sinta-se à vontade para:

- Reportar bugs
- Sugerir novas funcionalidades
- Enviar pull requests
- Melhorar a documentação

## 📞 Suporte

Se você encontrar algum problema ou tiver dúvidas:

1. Verifique se todas as dependências estão instaladas
2. Certifique-se de estar usando Python 3.8+
3. Teste com o arquivo `teste.csv` incluído no projeto

---

**Desenvolvido com ❤️ usando Python e Streamlit**