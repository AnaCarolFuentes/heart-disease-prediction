# Trabalho Prático 2 — Pré-Processamento e Análise Preditiva

**Aluna:** Ana Carolina Fuentes  
**Disciplina:** Inteligência Artificial  
**Curso:** Engenharia de Computação — 7° período  
**Instituição:** IFSULDEMINAS — Campus Poços de Caldas  
**Professor:** Douglas Castilho  
**Base de dados:** Cleveland Heart Disease (UCI Machine Learning Repository)

---

## 📋 Descrição

Este projeto realiza a construção de um pipeline completo de **pré-processamento de dados** e **análise preditiva** para classificação de doenças cardíacas. O objetivo é, a partir de 13 atributos clínicos de um paciente, prever a presença (`sick`) ou ausência (`buff`) de doença cardíaca com estenose superior a 50% em ao menos um vaso principal.

O trabalho está estruturado em duas grandes partes:

1. **Pré-Processamento** — Etapas 1 a 14: carregamento, análise exploratória, limpeza, codificação, normalização e redução de dimensionalidade (PCA).
2. **Análise Preditiva** — Treinamento e avaliação comparativa de três modelos de aprendizado supervisionado: K-NN, Árvore de Decisão e MLP (rede neural).

---

## 📁 Estrutura do Projeto

```
trabalho_2/
├── dados/
│   ├── cleve.csv                # Dados brutos (303 registros, 14 colunas)
│   ├── dados_processados.csv    # Dados limpos, codificados e normalizados (302 registros, 21 colunas)
│   └── dados_pca.csv            # Dados reduzidos via PCA com rótulo treino/teste (302 registros, 14 colunas)
├── graficos/
│   ├── histograma_age.png
│   ├── histograma_trestbps.png
│   ├── histograma_chol.png
│   ├── histograma_thalach.png
│   ├── histograma_oldpeak.png
│   └── histograma_ca.png
├── notebook/
│   └── analise.ipynb            # Notebook Jupyter com a análise completa (documento principal)
├── src/
│   ├── analise_exploratoria.py  # Análise exploratória: etapas 1 a 6
│   ├── pre_processamento.py     # Pipeline completo de pré-processamento: etapas 7 a 14
│   └── treinamento.py           # Treinamento e avaliação dos modelos
└── README.md                    
```

---

## 📊 Base de Dados — Cleveland Heart Disease

O dataset original contém **303 registros** de pacientes com **13 atributos preditivos** e **1 atributo alvo**:

| #  | Atributo   | Descrição                                           | Tipo        | Valores                                            |
|----|------------|-----------------------------------------------------|-------------|----------------------------------------------------|
| 1  | `age`      | Idade                                               | Numérico    | anos                                               |
| 2  | `sex`      | Sexo                                                | Categórico  | `male`, `fem`                                      |
| 3  | `cp`       | Tipo de dor torácica                                | Categórico  | `angina`, `asympt`, `notang`, `abnang`             |
| 4  | `trestbps` | Pressão arterial em repouso                         | Numérico    | mm Hg                                              |
| 5  | `chol`     | Colesterol sérico                                   | Numérico    | mg/dl                                              |
| 6  | `fbs`      | Glicemia em jejum > 120 mg/dl                       | Categórico  | `true`, `fal`                                      |
| 7  | `restecg`  | Resultado do eletrocardiograma em repouso           | Categórico  | `norm`, `hyp`, `abn`                               |
| 8  | `thalach`  | Frequência cardíaca máxima atingida                 | Numérico    | bpm                                                |
| 9  | `exang`    | Angina induzida por exercício                       | Categórico  | `true`, `fal`                                      |
| 10 | `oldpeak`  | Depressão do segmento ST induzida por exercício     | Numérico    | mm                                                 |
| 11 | `slope`    | Inclinação do segmento ST no pico do exercício      | Categórico  | `up`, `flat`, `down`                               |
| 12 | `ca`       | Número de vasos principais coloridos por fluoroscopia | Numérico  | 0–3 (contém `?` faltantes)                         |
| 13 | `thal`     | Resultado do teste de estresse com tálio            | Categórico  | `norm`, `fix`, `rev` (contém `?` faltantes)        |
| 14 | **`y`**    | **Diagnóstico (alvo)**                              | **Binário** | `buff` (saudável) / `sick` (doente)                |

**Referência:** Detrano et al. (1989). *International application of a new probability algorithm for the diagnosis of coronary artery disease.* American Journal of Cardiology.

---

## 🔧 Pré-Processamento — Decisões Tomadas

Cada etapa do pré-processamento foi documentada e justificada com base nas características dos dados e no domínio médico:

| Etapa | Descrição | Decisão / Resultado |
|-------|-----------|---------------------|
| 1–3   | Classificação dos atributos | 5 quantitativos, 8 qualitativos; target binário |
| 4–6   | Medidas de posição, dispersão e distribuição | Implementação **manual** (sem `pandas` interno) de média, mediana, moda, variância, desvio padrão, quartis e assimetria; 6 histogramas com curva gaussiana |
| 7     | Separação treino/teste | 70/30 **estratificado** (`random_state=42`) |
| 8     | Análise de relevância | Nenhum atributo removido: correlação máxima `|r| = 0,46`, variabilidade suficiente |
| 9     | Eliminação de exemplos | 1 duplicata removida (303 → 302); `ca`: 5 `?`, `thal`: 2 `?` |
| 10    | Análise amostral | Sem amostragem — base já pequena (302 exemplos) |
| 11    | Balanceamento | **Não aplicado** — classes quase balanceadas (~54% `buff` / ~46% `sick`, razão 1,19:1) |
| 12    | Limpeza | Outliers identificados via IQR mas **mantidos** (relevância clínica); `ca` preenchido com mediana (0), `thal` com moda (`norm`) |
| 13    | Codificação e normalização | Mapeamento binário (`sex`, `fbs`, `exang`, `y`); ordinal (`slope`); one-hot encoding (`cp`, `restecg`, `thal`); **Z-score** (não Min-Max — preserva outliers); resultado: 302 × 21 colunas |
| 14    | Redução de dimensionalidade | **PCA**: 12 componentes retêm 95% da variância (de 20 features → 12), 3 colunas redundantes do one-hot encoding eliminadas |

---

## 🤖 Modelos Preditivos

### Técnica de Validação

- **Stratified 10-Fold Cross-Validation** para seleção de hiperparâmetros
- **Hold-out 70/30** para avaliação final no conjunto de teste

### Métricas de Avaliação

- **Acurácia** (Accuracy) — proporção de acertos totais
- **Precisão** (Precision) — dos preditos como doentes, quantos realmente são
- **Revocação** (Recall) — dos realmente doentes, quantos foram detectados
- **F1-Score** — média harmônica entre Precisão e Revocação
- **Matriz de Confusão** — distribuição de acertos e erros por classe

### Modelos Testados

| Modelo                      | Dados          | Melhor Configuração      | Acurácia | Precisão | Recall | F1    |
|-----------------------------|----------------|--------------------------|----------|----------|--------|-------|
| Baseline (classe majoritária)| —             | —                        | 53,8%    | 0%       | 0%     | 0%    |
| **K-NN**                    | Completos      | K = 3                    | **81,3%**| 79,1%    | 80,9%  | **80,0%** |
| **K-NN + PCA**              | PCA (12 comp.) | K = 9                    | **82,4%**| 84,2%    | 76,2%  | **80,0%** |
| Árvore de Decisão           | Completos      | profundidade = 5         | 70,3%    | 71,4%    | 59,5%  | 64,9%  |
| Árvore de Decisão + PCA     | PCA (12 comp.) | profundidade = 10        | 75,8%    | 77,8%    | 66,7%  | 71,8%  |
| MLP (100,50)                | Completos      | ReLU, max_iter=1000      | 75,8%    | 83,3%    | 59,5%  | 69,4%  |
| MLP (50,25) + PCA           | PCA (12 comp.) | ReLU, max_iter=1000      | 74,7%    | 91,3%    | 50,0%  | 64,6%  |

### Principais Conclusões

- O **K-NN (K=3, dados completos)** obteve o melhor equilíbrio entre precisão (79,1%) e recall (80,9%), resultando no maior F1-Score (80,0%).
- O **K-NN com PCA (K=9)** atingiu a maior acurácia (82,4%), mas com recall ligeiramente inferior.
- A **MLP** apresentou alta precisão (83,3%) porém baixo recall (59,5%), indicando que perdeu muitos casos positivos — comportamento indesejável em diagnóstico médico.
- O **PCA** beneficiou o K-NN e a Árvore de Decisão (redução de ruído), mas degradou o desempenho da MLP (perda de informação relevante para a rede neural).

---

## ⚙️ Como Executar

### Requisitos

- Python 3.13+
- Bibliotecas: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`

### Instalação

```bash
# Criar e ativar o ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Instalar dependências
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Execução dos Scripts

Os scripts podem ser executados individualmente, na seguinte ordem:

```bash
# 1. Análise exploratória (etapas 1–6)
python src/analise_exploratoria.py

# 2. Pré-processamento completo (etapas 7–14)
python src/pre_processamento.py

# 3. Treinamento e avaliação dos modelos
python src/treinamento.py
```

Alternativamente, abra o notebook Jupyter para a análise interativa completa:

```bash
jupyter notebook notebook/analise.ipynb
```

### Observações

- Os caminhos são resolvidos automaticamente com `os.path` — os scripts funcionam de qualquer diretório.
- Os dados processados (`dados_processados.csv` e `dados_pca.csv`) são gerados por `pre_processamento.py` e consumidos por `treinamento.py`.

---

## 🛠️ Tecnologias Utilizadas

| Biblioteca     | Versão   | Uso                                            |
|----------------|----------|------------------------------------------------|
| Python         | 3.13.9   | Linguagem                                      |
| pandas         | —        | Manipulação e análise de dados                 |
| numpy          | —        | Operações numéricas                            |
| scikit-learn   | 1.9.0    | Modelos ML, PCA, validação cruzada, métricas   |
| matplotlib     | —        | Visualização (histogramas)                     |
| seaborn        | 0.13.2   | Estilização dos gráficos                       |
| Jupyter        | —        | Notebook interativo                            |

---

## 📝 Nota Acadêmica

Todas as funções estatísticas das etapas 4 a 6 (média, mediana, moda, variância, desvio padrão, quartis e assimetria) foram **implementadas manualmente** com `math` puro, sem utilizar métodos prontos do pandas, conforme exigência didática da disciplina.
