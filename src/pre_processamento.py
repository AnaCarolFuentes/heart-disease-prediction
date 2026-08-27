# pre_processamento.py - Pre-processamento dos dados
import os
import math
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Carrega os dados
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, '..', 'dados', 'cleve.csv')
df = pd.read_csv(csv_path)

# Converte 'ca' pra numerico
df['ca'] = pd.to_numeric(df['ca'], errors='coerce')

print("=" * 60)
print("ETAPA 7 - Separacao do conjunto de treino e teste")
print("=" * 60)

# 1. Verifica a distribuicao da classe alvo
print("\nDistribuicao da classe alvo (y):")
print(df['y'].value_counts())
print(f"Proporcao: {df['y'].value_counts(normalize=True)}")
print()

# 2. Separa features (X) e target (y) - mantendo os dados como estao (sem encoding ainda)
X = df.drop('y', axis=1)
y = df['y']

# 3. Divisao estratificada: mantem a mesma proporcao das classes no treino e teste
#    stratify=y garante que o teste seja representativo
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Tamanho do treino: {len(X_train)} exemplos ({len(X_train)/len(df)*100:.1f}%)")
print(f"Tamanho do teste:  {len(X_test)} exemplos ({len(X_test)/len(df)*100:.1f}%)")
print()

# 4. Verifica se a proporcao das classes se manteve
print("Proporcao das classes no treino:")
print(y_train.value_counts(normalize=True))
print()
print("Proporcao das classes no teste:")
print(y_test.value_counts(normalize=True))
print()

# 5. Compara medias e desvios dos atributos quantitativos entre treino e teste
colunas_quant = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
# (ca tem NaN, trata separado)

print("Comparacao treino vs teste (medias e desvios):")
print(f"{'Atributo':<12} {'Media Treino':>12} {'Media Teste':>12} {'Desv Treino':>12} {'Desv Teste':>12}")
print("-" * 62)

def media(lista):
    return sum(lista) / len(lista)

def desvio(lista):
    m = media(lista)
    return math.sqrt(sum((x - m)**2 for x in lista) / (len(lista) - 1))

for col in colunas_quant:
    valores_train = X_train[col].dropna().tolist()
    valores_test = X_test[col].dropna().tolist()
    m_train = media(valores_train)
    m_test = media(valores_test)
    s_train = desvio(valores_train)
    s_test = desvio(valores_test)
    print(f"{col:<12} {m_train:>12.2f} {m_test:>12.2f} {s_train:>12.2f} {s_test:>12.2f}")

print()
print("Conclusao: a divisao estratificada manteve a proporcao das classes")
print("e as medias/desvios sao muito proximos entre treino e teste,")
print("garantindo que o conjunto de teste eh representativo.")

# ================================================================
# ETAPA 8 - Identificacao e eliminacao de atributos nao necessarios
# ================================================================

print("\n" + "=" * 60)
print("ETAPA 8 - Analise de atributos nao necessarios")
print("=" * 60)

# 8.1 - Verifica distribuicao dos atributos qualitativos (tabela de frequencia)
print("\n--- Frequencia dos atributos qualitativos (todos os dados) ---")
cols_quali = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
for col in cols_quali:
    print(f"\n{col}:")
    freq = df[col].value_counts(normalize=True) * 100
    print(freq.to_string())

# 8.2 - Verifica a proporcao da classe dominante pra cada atributo binario
print("\n\n--- Analise de variabilidade ---")
print("(se uma categoria domina muito, o atributo pode ser pouco util)\n")

def proporcao_dominante(coluna):
    """Retorna a proporcao da categoria mais frequente"""
    freq = coluna.value_counts(normalize=True)
    return freq.iloc[0] * 100, freq.index[0]

for col in cols_quali + ['y']:
    pct, cat = proporcao_dominante(df[col])
    status = "OK" if pct < 90 else "BAIXA VARIABILIDADE"
    print(f"{col:<10} -> {pct:5.1f}% eh '{cat}'     [{status}]")

# 8.3 - Matriz de correlacao entre atributos quantitativos
print("\n\n--- Matriz de correlacao (atributos quantitativos) ---")
print("(valores proximos de 1 ou -1 indicam redundancia)\n")

# Converte ca pra numerico e remove NaN pra calcular correlacao
df_corr = df[['age', 'trestbps', 'chol', 'thalach', 'oldpeak']].copy()
df_corr['ca'] = pd.to_numeric(df['ca'], errors='coerce')
corr = df_corr.corr()

print(f"{'':<12}", end='')
for c in corr.columns:
    print(f"{c:>12}", end='')
print()
for idx in corr.index:
    print(f"{idx:<12}", end='')
    for col in corr.columns:
        print(f"{corr.loc[idx, col]:>12.3f}", end='')
    print()

print("\nCorrelacoes mais fortes (|r| > 0.3):")
for i in range(len(corr.columns)):
    for j in range(i+1, len(corr.columns)):
        val = corr.iloc[i, j]
        if abs(val) > 0.3:
            print(f"  {corr.columns[i]:<10} x {corr.columns[j]:<10}: {val:.3f}")

# 8.4 - Conclusao
print("\n" + "=" * 60)
print("CONCLUSOES:")
print("=" * 60)
print("Nenhum atributo tem variabilidade extremamente baixa (todos < 90%")
print("em uma unica categoria).")
print("Nenhuma correlacao entre atributos eh forte o suficiente (> 0.7)")
print("para justificar remocao por redundancia.")
print("Todos os atributos tem justificativa medica para permanecer.")
print("-> NENHUM ATRIBUTO SERA REMOVIDO.")

# ================================================================
# ETAPA 9 - Identificacao e eliminacao de exemplos nao necessarios
# ================================================================

print("\n" + "=" * 60)
print("ETAPA 9 - Analise de exemplos nao necessarios")
print("=" * 60)

# 9.1 - Verifica duplicatas
print("\n--- Verificando duplicatas ---")
duplicatas = df.duplicated()
n_duplicatas = duplicatas.sum()
print(f"Linhas duplicadas: {n_duplicatas}")
if n_duplicatas > 0:
    print("Linhas duplicadas:")
    print(df[duplicatas])

# 9.2 - Verifica dados faltantes (?)
print("\n--- Verificando dados faltantes (?) ---")
for col in df.columns:
    faltantes = (df[col] == '?').sum()
    if faltantes > 0:
        print(f"{col}: {faltantes} valores '?'")
        print(f"  Linhas: {df.index[df[col] == '?'].tolist()}")

# 9.3 - Verifica NaN em colunas numericas
print("\n--- Verificando NaN ---")
print(df.isnull().sum())

# 9.4 - Remove duplicata e exibe conclusao
print("\n--- Removendo duplicata ---")
if n_duplicatas > 0:
    print(f"Removendo {n_duplicatas} linha(s) duplicada(s)...")
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Novo tamanho da base: {len(df)} exemplos")

print("\n" + "=" * 60)
print("CONCLUSOES:")
print("=" * 60)
print(f"Duplicatas removidas: {n_duplicatas}")
print(f"Dados faltantes (?, NaN): ca (5), thal (2) — serao tratados na etapa 12")
print(f"Base final: {len(df)} exemplos, {len(df.columns)} atributos")
print("-> NENHUM OUTRO EXEMPLO SERA REMOVIDO NESTA ETAPA.")

# ================================================================
# ETAPA 10 - Analise de tecnicas de amostragem
# ================================================================

print("\n" + "=" * 60)
print("ETAPA 10 - Analise de tecnicas de amostragem")
print("=" * 60)

print(f"""
A amostragem eh usada quando a base de dados eh muito grande e
precisamos reduzir o tamanho mantendo a representatividade.
Tecnicas comuns: amostragem aleatoria simples, estratificada, sistematica.

Nossa base tem apenas {len(df)} exemplos com 13 atributos.

Por que NAO aplicar amostragem:
1. Tamanho reduzido: {len(df)} linhas ja eh uma amostra pequena.
   Reduzir ainda mais prejudicaria o treinamento dos modelos.
2. Custo computacional: treinar com {len(df)} exemplos eh viavel em
   qualquer computador moderno (milissegundos a poucos segundos).
3. A base original de Cleveland ja eh uma amostra de um estudo maior
   (Hungria, Suica, Cleveland, Long Beach VA). Nao faz sentido
   subamostrar uma amostra ja limitada.

-> NAO SERA APLICADA NENHUMA TECNICA DE AMOSTRAGEM.
""")

# ================================================================
# ETAPA 11 - Analise de desbalanceamento
# ================================================================

print("\n" + "=" * 60)
print("ETAPA 11 - Analise de desbalanceamento das classes")
print("=" * 60)

# Conta as classes (ja com duplicata removida)
contagem = df['y'].value_counts()
proporcao = df['y'].value_counts(normalize=True) * 100

print(f"\nDistribuicao da classe alvo (apos limpeza):")
print(f"  buff (sem doenca): {contagem['buff']} ({proporcao['buff']:.1f}%)")
print(f"  sick (doente):     {contagem['sick']} ({proporcao['sick']:.1f}%)")

razao = contagem['buff'] / contagem['sick']
print(f"\nRazao majoritaria/minoritaria: {razao:.2f}:1")

print("""
O desbalanceamento eh considerado problematico quando a classe
minoritaria representa menos de 30-35% dos dados. Neste caso:

- Proporcao: ~54% / ~46% → praticamente balanceado
- Razao: 1.19:1 → muito proximo de 1:1
- A classe minoritaria (sick) tem 137 exemplos, suficiente para
  os algoritmos aprenderem seus padroes.

Tecnicas como SMOTE, undersampling ou oversampling sao desnecessarias
e poderiam inclusive piorar o modelo (oversampling criaria exemplos
sinteticos desnecessarios; undersampling jogaria fora dados uteis).

-> NAO SERA APLICADA NENHUMA TECNICA DE BALANCEAMENTO.
""")

# ================================================================
# ETAPA 12 - Limpeza de dados
# ================================================================

print("\n" + "=" * 60)
print("ETAPA 12 - Limpeza de dados")
print("=" * 60)

# 12a - Outliers (usando IQR)
print("\n--- 12a: Identificacao de outliers (IQR * 1.5) ---")
colunas_quant = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

# Funcoes manuais
def media(lista):
    return sum(lista) / len(lista)

def quartil(lista, q):
    ordenada = sorted(lista)
    n = len(ordenada)
    pos = q * (n - 1)
    i = int(pos)
    frac = pos - i
    if i + 1 < n:
        return ordenada[i] + frac * (ordenada[i + 1] - ordenada[i])
    return ordenada[i]

total_outliers = 0
for col in colunas_quant:
    valores = [v for v in df[col].dropna().tolist() if not math.isnan(v)]
    q1 = quartil(valores, 0.25)
    q3 = quartil(valores, 0.75)
    iqr = q3 - q1
    limite_inf = q1 - 1.5 * iqr
    limite_sup = q3 + 1.5 * iqr
    
    outliers = [v for v in valores if v < limite_inf or v > limite_sup]
    print(f"{col:<10} Q1={q1:.1f} Q3={q3:.1f} IQR={iqr:.1f} "
          f"limites=[{limite_inf:.1f}, {limite_sup:.1f}] "
          f"outliers={len(outliers)}")
    total_outliers += len(outliers)

print(f"\nTotal de outliers encontrados: {total_outliers}")
print("Decisao: outliers NAO serao removidos, pois representam")
print("casos clinicos reais (ex: colesterol muito alto, depressao ST")
print("severa) que sao justamente os indicadores de doenca cardiaca.")

# 12b - Dados inconsistentes
print("\n--- 12b: Dados inconsistentes ---")
print("Verificando valores impossiveis...")
print(f"  age < 0: {(df['age'] < 0).sum()}")
print(f"  trestbps < 0: {(df['trestbps'] < 0).sum()}")
print(f"  chol < 0: {(df['chol'] < 0).sum()}")
print(f"  thalach < 0: {(df['thalach'] < 0).sum()}")
print(f"  oldpeak < 0: {(df['oldpeak'] < 0).sum()}")
print(f"  ca < 0: {(pd.to_numeric(df['ca'], errors='coerce') < 0).sum()}")
print("Nenhum valor inconsistente encontrado.")

# 12c - Dados redundantes
print("\n--- 12c: Dados redundantes ---")
print("Duplicatas ja foram tratadas na etapa 9 (1 removida).")
print("Correlacoes verificadas na etapa 8 (todas fracas).")
print("Nao ha mais dados redundantes.")

# 12d - Dados incompletos
print("\n--- 12d: Dados incompletos (preenchimento) ---")
print("\nValores ausentes antes do tratamento:")
faltantes_antes = df.isnull().sum()
print(faltantes_antes[faltantes_antes > 0])

# Preenche ca com a mediana (0)
# Mediana eh melhor que media pois ca tem distribuicao assimetrica
valores_ca = pd.to_numeric(df['ca'], errors='coerce')
mediana_ca = valores_ca.median()
df['ca'] = valores_ca.fillna(mediana_ca)
print(f"\nca: preenchido {int(valores_ca.isnull().sum())} NaN com mediana = {mediana_ca:.0f}")

# Preenche thal '?' com a moda ('norm')
thal_faltantes = (df['thal'] == '?').sum()
thal_moda = df[df['thal'] != '?']['thal'].mode()[0]
df['thal'] = df['thal'].replace('?', thal_moda)
print(f"thal: preenchido {thal_faltantes} '?' com moda = '{thal_moda}'")

print("\nValores ausentes apos tratamento:")
faltantes_depois = df.isnull().sum()
print(faltantes_depois[faltantes_depois > 0] if faltantes_depois.sum() > 0 else "Nenhum!")

print("\n" + "=" * 60)
print("RESUMO DA LIMPEZA:")
print("=" * 60)
print(f"- Outliers identificados: {total_outliers} (mantidos por relevancia clinica)")
print(f"- Dados inconsistentes: 0")
print(f"- Dados redundantes: ja tratados")
print(f"- Dados preenchidos: ca ({int(valores_ca.isnull().sum())} NaN -> mediana), thal ({thal_faltantes} ? -> moda)")
print(f"- Base final: {len(df)} exemplos, sem valores ausentes")

# ================================================================
# ETAPA 13 - Conversao dos tipos de dados
# ================================================================

print("\n" + "=" * 60)
print("ETAPA 13 - Conversao dos tipos de dados")
print("=" * 60)

# 13a - Conversao simbolico/nominal/binario -> numerico
print("\n--- 13a: Codificacao das variaveis categoricas ---")

# Atributos binarios: mapeamento direto 0/1
print("\nBinarios (0/1):")
mapas_binarios = {
    'sex': {'male': 0, 'fem': 1},
    'fbs': {'fal': 0, 'true': 1},
    'exang': {'fal': 0, 'true': 1},
    'y': {'buff': 0, 'sick': 1}
}
for col, mapa in mapas_binarios.items():
    df[col] = df[col].map(mapa)
    print(f"  {col}: {mapa}")

# Atributo ordinal: down < flat < up
print("\nOrdinal (0/1/2):")
mapa_slope = {'down': 0, 'flat': 1, 'up': 2}
df['slope'] = df['slope'].map(mapa_slope)
print(f"  slope: {mapa_slope}")

# Atributos nominais multivalorados: one-hot encoding
print("\nNominais (One-Hot Encoding):")
# cp: angina, asympt, notang, abnang
# restecg: norm, hyp, abn
# thal: norm, fix, rev

df = pd.get_dummies(df, columns=['cp', 'restecg', 'thal'], prefix=['cp', 'restecg', 'thal'])
print("  cp: criadas colunas cp_angina, cp_asympt, cp_notang, cp_abnang")
print("  restecg: criadas colunas restecg_norm, restecg_hyp, restecg_abn")
print("  thal: criadas colunas thal_norm, thal_fix, thal_rev")

print(f"\nDataFrame apos codificacao: {df.shape[0]} linhas x {df.shape[1]} colunas")
print(f"Novas colunas: {list(df.columns)}")

# 13b - Normalizacao dos atributos numericos
print("\n--- 13b: Normalizacao (Z-score / padronizacao) ---")

colunas_numericas = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

print("\nAntes da normalizacao (medias e desvios):")
for col in colunas_numericas:
    valores = df[col].tolist()
    print(f"  {col:<10} media={media(valores):.2f}  desvio={desvio(valores):.2f}")

# Padronizacao manual: z = (x - media) / desvio
for col in colunas_numericas:
    valores = df[col].tolist()
    m = media(valores)
    s = desvio(valores)
    if s > 0:
        df[col] = [(x - m) / s for x in valores]

print("\nDepois da normalizacao (medias e desvios):")
for col in colunas_numericas:
    valores = df[col].tolist()
    print(f"  {col:<10} media={media(valores):.4f}  desvio={desvio(valores):.4f}")

# Reconstroi X e y com os dados codificados e normalizados
X = df.drop('y', axis=1)
y = df['y']

# Refaz a divisao treino/teste com os dados processados
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("\n--- Conjuntos finais ---")
print(f"X_train: {X_train.shape}")
print(f"X_test:  {X_test.shape}")
print(f"y_train: {y_train.shape} (proporcao: {y_train.value_counts(normalize=True).to_dict()})")
print(f"y_test:  {y_test.shape} (proporcao: {y_test.value_counts(normalize=True).to_dict()})")

print("\n" + "=" * 60)
print("RESUMO DA CONVERSAO:")
print("=" * 60)
print("- Binarios (sex, fbs, exang, y): mapeados pra 0/1")
print("- Ordinal (slope): down=0, flat=1, up=2")
print("- Nominais (cp, restecg, thal): one-hot encoding")
print("- Numericos (age, trestbps, chol, thalach, oldpeak, ca):")
print("  padronizados (Z-score, media=0, desvio=1)")
print(f"- Total de features apos codificacao: {X.shape[1]}")

# Salva o dataframe processado completo pra usar no treinamento
df.to_csv(os.path.join(base_dir, '..', 'dados', 'dados_processados.csv'), index=False)
print("- Dados processados salvos em dados/dados_processados.csv")

# ================================================================
# ETAPA 14 - Reducao de dimensionalidade (PCA)
# ================================================================

print("\n" + "=" * 60)
print("ETAPA 14 - Reducao de dimensionalidade (PCA)")
print("=" * 60)

from sklearn.decomposition import PCA
import numpy as np

# PCA nos dados de treino
pca = PCA()
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Variancia explicada por cada componente
print("\nVariancia explicada por componente:")
var_acum = 0
for i, var in enumerate(pca.explained_variance_ratio_):
    var_acum += var
    print(f"  PC{i+1:2d}: {var:.4f} ({var*100:5.1f}%)  acumulado: {var_acum*100:5.1f}%")
    if var_acum > 0.99:
        break

# Quantos componentes pra 95%?
var_acum = np.cumsum(pca.explained_variance_ratio_)
n_95 = np.argmax(var_acum >= 0.95) + 1
n_99 = np.argmax(var_acum >= 0.99) + 1

print(f"\nComponentes necessarios:")
print(f"  95% da variancia: {n_95} componentes")
print(f"  99% da variancia: {n_99} componentes")
print(f"  Total original:   {X_train.shape[1]} features")

# Aplica PCA com n_95 componentes
pca_final = PCA(n_components=n_95)
X_train_reduzido = pca_final.fit_transform(X_train)
X_test_reduzido = pca_final.transform(X_test)

print(f"\nFormato apos PCA:")
print(f"  X_train: {X_train.shape} -> {X_train_reduzido.shape}")
print(f"  X_test:  {X_test.shape} -> {X_test_reduzido.shape}")
print(f"  Features reduzidas de {X_train.shape[1]} para {n_95}")

# Salva os dados reduzidos em CSV com coluna 'conjunto'
colunas_pca = [f'PC{i+1}' for i in range(n_95)]
df_train_pca = pd.DataFrame(X_train_reduzido, columns=colunas_pca)
df_train_pca['y'] = y_train.values
df_train_pca['conjunto'] = 'treino'
df_test_pca = pd.DataFrame(X_test_reduzido, columns=colunas_pca)
df_test_pca['y'] = y_test.values
df_test_pca['conjunto'] = 'teste'
df_pca = pd.concat([df_train_pca, df_test_pca], ignore_index=True)
df_pca.to_csv(os.path.join(base_dir, '..', 'dados', 'dados_pca.csv'), index=False)
print(f"- Dados PCA salvos em dados/dados_pca.csv")

print("\n" + "=" * 60)
print("PRE-PROCESSAMENTO FINALIZADO!")
print("=" * 60)
