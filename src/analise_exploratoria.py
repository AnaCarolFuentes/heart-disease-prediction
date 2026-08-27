import os
import math
import pandas as pd

# Garante que o caminho funcione independente de onde o script for executado
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(base_dir, '..', 'dados', 'cleve.csv')

# Etapa 1 - Carregando os dados
df = pd.read_csv(csv_path)

print("=== Primeiras 5 linhas ===")
print(df.head())
print()

print("=== Atributo alvo (y) ===")
print(df['y'].head())
print()

# Converte 'ca' pra numerico, '?' vira NaN
df['ca'] = pd.to_numeric(df['ca'], errors='coerce')

# Funcoes manuais (sem usar metodos prontos do pandas)

def media(lista):
    return sum(lista) / len(lista)

def mediana(lista):
    ordenada = sorted(lista)
    n = len(ordenada)
    meio = n // 2
    if n % 2 == 0:
        return (ordenada[meio - 1] + ordenada[meio]) / 2
    return ordenada[meio]

def moda(lista):
    contagem = {}
    for v in lista:
        contagem[v] = contagem.get(v, 0) + 1
    mais_frequente = max(contagem, key=contagem.get)
    return mais_frequente

def variancia(lista):
    m = media(lista)
    return sum((x - m) ** 2 for x in lista) / (len(lista) - 1)

def desvio_padrao(lista):
    return math.sqrt(variancia(lista))

def quartil(lista, q):
    ordenada = sorted(lista)
    n = len(ordenada)
    pos = q * (n - 1)
    i = int(pos)
    frac = pos - i
    if i + 1 < n:
        return ordenada[i] + frac * (ordenada[i + 1] - ordenada[i])
    return ordenada[i]

colunas_quant = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

# Etapa 4 - Medidas de localidade manuais
print("=== Media ===")
for col in colunas_quant:
    valores = [v for v in df[col].dropna().tolist() if not math.isnan(v)]
    print(f'{col}: {media(valores):.2f}')
print()

print("=== Mediana ===")
for col in colunas_quant:
    valores = [v for v in df[col].dropna().tolist() if not math.isnan(v)]
    print(f'{col}: {mediana(valores):.2f}')
print()

print("=== Moda ===")
for col in colunas_quant:
    valores = [v for v in df[col].dropna().tolist() if not math.isnan(v)]
    print(f'{col}: {moda(valores):.2f}')

# Etapa 5 - Medidas de espalhamento manuais
print()
for col in colunas_quant:
    valores = [v for v in df[col].dropna().tolist() if not math.isnan(v)]
    print(f'--- {col} ---')
    print(f'Amplitude: {max(valores) - min(valores):.2f}')
    print(f'Variancia: {variancia(valores):.2f}')
    print(f'Desvio padrao: {desvio_padrao(valores):.2f}')
    cv = (desvio_padrao(valores) / media(valores)) * 100
    print(f'Coeficiente de variacao: {cv:.2f}%')
    q1 = quartil(valores, 0.25)
    q2 = quartil(valores, 0.50)
    q3 = quartil(valores, 0.75)
    print(f'Q1: {q1:.2f} | Q2: {q2:.2f} | Q3: {q3:.2f}')
    print(f'IQR: {q3 - q1:.2f}')
    print()

# Etapa 6 - Medidas de distribuicao manuais
import numpy as np
import matplotlib.pyplot as plt

def assimetria(lista):
    n = len(lista)
    m = media(lista)
    s = desvio_padrao(lista)
    soma_cubos = sum((x - m) ** 3 for x in lista)
    return (n / ((n - 1) * (n - 2))) * (soma_cubos / (s ** 3)) if s > 0 else 0

print("=== Assimetria ===")
for col in colunas_quant:
    valores = [v for v in df[col].dropna().tolist() if not math.isnan(v)]
    sk = assimetria(valores)
    direcao = "simetrica" if abs(sk) < 0.5 else ("assimetrica a direita" if sk > 0 else "assimetrica a esquerda")
    print(f'{col}: {sk:.4f} ({direcao})')
print()

# Histograma + Gaussiana para cada atributo quantitativo
for col in colunas_quant:
    valores = [v for v in df[col].dropna().tolist() if not math.isnan(v)]
    
    # Histograma manual: conta frequencia por faixa
    n_bins = 10
    minimo = min(valores)
    maximo = max(valores)
    largura = (maximo - minimo) / n_bins
    
    bins = [minimo + i * largura for i in range(n_bins + 1)]
    frequencias = [0] * n_bins
    for v in valores:
        for i in range(n_bins):
            if i == n_bins - 1:
                if bins[i] <= v <= bins[i + 1]:
                    frequencias[i] += 1
                    break
            else:
                if bins[i] <= v < bins[i + 1]:
                    frequencias[i] += 1
                    break

    # Plota o histograma
    plt.figure(figsize=(8, 5))
    plt.bar(bins[:-1], frequencias, width=largura, alpha=0.7, 
            edgecolor='black', align='edge', label='Histograma')
    
    # Curva gaussiana (distribuicao normal teorica com mesma media e desvio)
    x = np.linspace(minimo, maximo, 200)
    m = media(valores)
    s = desvio_padrao(valores)
    if s > 0:
        gauss = (1 / (s * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - m) / s) ** 2)
        # Escala a gaussiana pra altura do histograma
        gauss = gauss * len(valores) * largura
        plt.plot(x, gauss, 'r-', linewidth=2, label='Curva Gaussiana')
    
    plt.title(f'{col}\n(media={m:.2f}, desvio={s:.2f}, assimetria={assimetria(valores):.2f})')
    plt.xlabel(col)
    plt.ylabel('Frequencia')
    plt.legend()
    plt.savefig(f'../graficos/histograma_{col}.png')
    plt.close()
    print(f'Grafico salvo: ../graficos/histograma_{col}.png')
