# treinamento.py - Treinamento e avaliacao dos modelos
import os
import math
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

base_dir = os.path.dirname(os.path.abspath(__file__))

# Carrega os dados processados (CSV)
df = pd.read_csv(os.path.join(base_dir, '..', 'dados', 'dados_processados.csv'))
X = df.drop('y', axis=1)
y = df['y']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Carrega os dados com PCA (CSV)
df_pca = pd.read_csv(os.path.join(base_dir, '..', 'dados', 'dados_pca.csv'))
X_train_pca = df_pca[df_pca['conjunto'] == 'treino'].drop(['y', 'conjunto'], axis=1).values
X_test_pca = df_pca[df_pca['conjunto'] == 'teste'].drop(['y', 'conjunto'], axis=1).values
y_train_pca = df_pca[df_pca['conjunto'] == 'treino']['y'].values
y_test_pca = df_pca[df_pca['conjunto'] == 'teste']['y'].values

print("=" * 60)
print("TREINAMENTO E AVALIACAO DOS MODELOS")
print("=" * 60)
print(f"\nDados carregados:")
print(f"  Completo: X_train={X_train.shape}, X_test={X_test.shape}")
print(f"  PCA:      X_train={X_train_pca.shape}, X_test={X_test_pca.shape}")

# ================================================================
# PASSO 1 - Tecnica de validacao
# ================================================================
print("\n" + "=" * 60)
print("PASSO 1 - Tecnica de validacao")
print("=" * 60)
print("""
Tecnica escolhida: Stratified K-Fold Cross-Validation (k=10)

Por que?
- Hold-out (70/30): ja usamos na etapa 7. O conjunto de teste
  esta separado e sera usado APENAS na avaliacao final.
- Cross-validation: no conjunto de TREINO, dividimos em 10 folds.
  O modelo treina em 9 e valida em 1, repetindo 10 vezes.
  Isso da uma estimativa mais robusta do desempenho real.
- Stratified: garante que cada fold tenha a mesma proporcao
  de classes (buff/sick) que o conjunto original.

Fluxo:
  1. Treinar modelo com cross-validation nos dados de treino
  2. Ajustar hiperparametros com base na media dos folds
  3. Avaliar modelo FINAL no conjunto de teste (nunca visto)
""")

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

# ================================================================
# PASSO 2 - Metricas de avaliacao
# ================================================================
print("=" * 60)
print("PASSO 2 - Metricas de avaliacao")
print("=" * 60)
print("""
Metricas escolhidas:

1. Acuracia: (VP + VN) / Total
   -> Proporcao de acertos gerais. Boa quando as classes
      sao balanceadas (nosso caso: 54/46).

2. Precisao: VP / (VP + FP)
   -> Dos pacientes que o modelo disse "doente", quantos
      realmente estao doentes? Importante pra evitar alarmes falsos.

3. Recall (sensibilidade): VP / (VP + FN)
   -> Dos pacientes realmente doentes, quantos o modelo
      detectou? Importante pra nao deixar doente passar batido.

4. F1-Score: media harmonica entre precisao e recall
   -> Balanco entre as duas. Usado quando precisao e recall
      sao igualmente importantes.

5. Matriz de confusao:
         Predito Buff  Predito Sick
   Real Buff     VN          FP
   Real Sick     FN          VP
""")

def avaliar_modelo(modelo, X_treino, y_treino, X_teste, y_teste, nome=""):
    """Treina e avalia um modelo, retornando as metricas"""
    modelo.fit(X_treino, y_treino)
    y_pred = modelo.predict(X_teste)
    
    acc = accuracy_score(y_teste, y_pred)
    prec = precision_score(y_teste, y_pred, zero_division=0)
    rec = recall_score(y_teste, y_pred, zero_division=0)
    f1 = f1_score(y_teste, y_pred, zero_division=0)
    cm = confusion_matrix(y_teste, y_pred)
    
    return {'modelo': nome, 'acuracia': acc, 'precisao': prec,
            'recall': rec, 'f1': f1, 'matriz_confusao': cm}

def cross_val_avaliar(modelo, X, y, nome=""):
    """Avalia modelo com cross-validation"""
    acc = cross_val_score(modelo, X, y, cv=skf, scoring='accuracy').mean()
    prec = cross_val_score(modelo, X, y, cv=skf, scoring='precision').mean()
    rec = cross_val_score(modelo, X, y, cv=skf, scoring='recall').mean()
    f1 = cross_val_score(modelo, X, y, cv=skf, scoring='f1').mean()
    
    print(f"\n{nome} - Cross-Validation (10-fold):")
    print(f"  Acuracia media:  {acc:.4f}")
    print(f"  Precisao media:  {prec:.4f}")
    print(f"  Recall medio:    {rec:.4f}")
    print(f"  F1-Score medio:  {f1:.4f}")
    
    return {'modelo': nome, 'cv_acuracia': acc, 'cv_precisao': prec,
            'cv_recall': rec, 'cv_f1': f1}

resultados = []

# ================================================================
# PASSO 3 - Baseline (classe majoritaria)
# ================================================================
print("=" * 60)
print("PASSO 3 - Baseline (classe majoritaria)")
print("=" * 60)
print("""
O baseline eh o modelo mais simples possivel: sempre preve a classe
que mais aparece nos dados de treino (no caso, "buff" = sem doenca).

Serve como referencia minima: qualquer modelo util precisa superar isso.
Se um modelo tiver acuracia menor que o baseline, eh melhor chutar sempre
a mesma coisa e nem usar machine learning.
""")

# Baseline: sempre chuta a classe mais frequente no treino
classe_majoritaria = y_train.mode()[0]
y_pred_baseline = np.full_like(y_test, classe_majoritaria)

acc_bl = accuracy_score(y_test, y_pred_baseline)
prec_bl = precision_score(y_test, y_pred_baseline, zero_division=0)
rec_bl = recall_score(y_test, y_pred_baseline, zero_division=0)
f1_bl = f1_score(y_test, y_pred_baseline, zero_division=0)

print(f"Classe majoritaria: {classe_majoritaria} ({'sick' if classe_majoritaria == 1 else 'buff'})")
print(f"\nResultados no conjunto de teste:")
print(f"  Acuracia:  {acc_bl:.4f}")
print(f"  Precisao:  {prec_bl:.4f}")
print(f"  Recall:    {rec_bl:.4f}")
print(f"  F1-Score:  {f1_bl:.4f}")
print(f"\nObservacao: sempre chutar 'buff' acerta todos os saudaveis,")
print(f"mas ERRA TODOS os doentes (recall=0). Por isso acuracia sozinha")
print(f"nao conta a historia completa.")

resultados.append({'modelo': 'Baseline (majoritaria)', 'acuracia': acc_bl,
                   'precisao': prec_bl, 'recall': rec_bl, 'f1': f1_bl})

# ================================================================
# PASSO 4 - K-NN (K-Nearest Neighbors)
# ================================================================
print("\n" + "=" * 60)
print("PASSO 4 - K-NN (K-Nearest Neighbors)")
print("=" * 60)
print("""
K-NN classifica um novo paciente olhando os K pacientes mais
parecidos (vizinhos mais proximos) e faz uma votacao.

Hiperparametro principal: K (quantos vizinhos consultar)
- K pequeno (1, 3): modelo complexo, pode dar overfitting
- K grande (15, 20): modelo simples, pode dar underfitting

Vamos testar varios valores de K com cross-validation pra achar o melhor.
""")

from sklearn.neighbors import KNeighborsClassifier

# Testa varios valores de K com cross-validation
print("\nTestando valores de K (completo, 20 features):")
melhor_k = 1
melhor_acc = 0
for k in [1, 3, 5, 7, 9, 11, 15, 20]:
    knn = KNeighborsClassifier(n_neighbors=k)
    acc = cross_val_score(knn, X_train, y_train, cv=skf, scoring='accuracy').mean()
    print(f"  K={k:2d}: acuracia CV = {acc:.4f}")
    if acc > melhor_acc:
        melhor_acc = acc
        melhor_k = k

print(f"\nMelhor K: {melhor_k} (acuracia CV: {melhor_acc:.4f})")

# Treina o modelo final com o melhor K e avalia no teste
knn_final = KNeighborsClassifier(n_neighbors=melhor_k)
knn_final.fit(X_train, y_train)
y_pred_knn = knn_final.predict(X_test)

acc_knn = accuracy_score(y_test, y_pred_knn)
prec_knn = precision_score(y_test, y_pred_knn, zero_division=0)
rec_knn = recall_score(y_test, y_pred_knn, zero_division=0)
f1_knn = f1_score(y_test, y_pred_knn, zero_division=0)
cm_knn = confusion_matrix(y_test, y_pred_knn)

print(f"\nK-NN (K={melhor_k}) - Resultado no teste:")
print(f"  Acuracia:  {acc_knn:.4f}")
print(f"  Precisao:  {prec_knn:.4f}")
print(f"  Recall:    {rec_knn:.4f}")
print(f"  F1-Score:  {f1_knn:.4f}")
print(f"  Matriz de confusao:\n{cm_knn}")

resultados.append({'modelo': f'K-NN (K={melhor_k})', 'acuracia': acc_knn,
                   'precisao': prec_knn, 'recall': rec_knn, 'f1': f1_knn})

# K-NN com dados PCA
print(f"\nK-NN com PCA (12 componentes):")
melhor_k_pca = 1
melhor_acc_pca = 0
for k in [1, 3, 5, 7, 9, 11, 15, 20]:
    knn = KNeighborsClassifier(n_neighbors=k)
    acc = cross_val_score(knn, X_train_pca, y_train_pca, cv=skf, scoring='accuracy').mean()
    if acc > melhor_acc_pca:
        melhor_acc_pca = acc
        melhor_k_pca = k

print(f"  Melhor K: {melhor_k_pca} (acuracia CV: {melhor_acc_pca:.4f})")

knn_pca = KNeighborsClassifier(n_neighbors=melhor_k_pca)
knn_pca.fit(X_train_pca, y_train_pca)
y_pred_knn_pca = knn_pca.predict(X_test_pca)

acc_knn_pca = accuracy_score(y_test_pca, y_pred_knn_pca)
prec_knn_pca = precision_score(y_test_pca, y_pred_knn_pca, zero_division=0)
rec_knn_pca = recall_score(y_test_pca, y_pred_knn_pca, zero_division=0)
f1_knn_pca = f1_score(y_test_pca, y_pred_knn_pca, zero_division=0)

print(f"  Acuracia:  {acc_knn_pca:.4f}")
print(f"  Precisao:  {prec_knn_pca:.4f}")
print(f"  Recall:    {rec_knn_pca:.4f}")
print(f"  F1-Score:  {f1_knn_pca:.4f}")

resultados.append({'modelo': f'K-NN PCA (K={melhor_k_pca})', 'acuracia': acc_knn_pca,
                   'precisao': prec_knn_pca, 'recall': rec_knn_pca, 'f1': f1_knn_pca})

# ================================================================
# PASSO 5 - Arvore de Decisao
# ================================================================
print("\n" + "=" * 60)
print("PASSO 5 - Arvore de Decisao")
print("=" * 60)
print("""
A arvore de decisao faz perguntas sequenciais sobre os atributos
(ex: "colesterol > 240?" -> "idade > 50?" -> "doente").

Hiperparametro principal: profundidade maxima (max_depth)
- Baixa (3-5): arvore simples, underfitting
- Alta (10+): arvore complexa, overfitting
- None: cresce ate a pureza total, quase certeza de overfitting

Vamos testar varias profundidades com cross-validation.
Usamos Gini como criterio de impureza: mede o grau de "mistura"
das classes em cada no. Gini = 0 significa no puro (so uma classe).
""")

from sklearn.tree import DecisionTreeClassifier

# Testa varias profundidades com Gini
print("\nTestando max_depth (com Gini, 20 features):")
melhor_d = None
melhor_acc_tree = 0
for d in [3, 5, 7, 10, None]:
    tree = DecisionTreeClassifier(max_depth=d, criterion='gini', random_state=42)
    acc = cross_val_score(tree, X_train, y_train, cv=skf, scoring='accuracy').mean()
    label = str(d) if d else 'sem limite'
    print(f"  max_depth={label:>10}: acuracia CV = {acc:.4f}")
    if acc > melhor_acc_tree:
        melhor_acc_tree = acc
        melhor_d = d

print(f"\nMelhor max_depth: {melhor_d} (acuracia CV: {melhor_acc_tree:.4f})")

tree_final = DecisionTreeClassifier(max_depth=melhor_d, random_state=42)
tree_final.fit(X_train, y_train)
y_pred_tree = tree_final.predict(X_test)

acc_tree = accuracy_score(y_test, y_pred_tree)
prec_tree = precision_score(y_test, y_pred_tree, zero_division=0)
rec_tree = recall_score(y_test, y_pred_tree, zero_division=0)
f1_tree = f1_score(y_test, y_pred_tree, zero_division=0)
cm_tree = confusion_matrix(y_test, y_pred_tree)

print(f"\nArvore (max_depth={melhor_d}) - Resultado no teste:")
print(f"  Acuracia:  {acc_tree:.4f}")
print(f"  Precisao:  {prec_tree:.4f}")
print(f"  Recall:    {rec_tree:.4f}")
print(f"  F1-Score:  {f1_tree:.4f}")
print(f"  Matriz de confusao:\n{cm_tree}")

resultados.append({'modelo': f'Arvore (max_depth={melhor_d})', 'acuracia': acc_tree,
                   'precisao': prec_tree, 'recall': rec_tree, 'f1': f1_tree})

# Arvore com PCA
print(f"\nArvore com PCA (12 componentes):")
melhor_d_pca = None
melhor_acc_tree_pca = 0
for d in [3, 5, 7, 10, None]:
    tree = DecisionTreeClassifier(max_depth=d, random_state=42)
    acc = cross_val_score(tree, X_train_pca, y_train_pca, cv=skf, scoring='accuracy').mean()
    if acc > melhor_acc_tree_pca:
        melhor_acc_tree_pca = acc
        melhor_d_pca = d

print(f"  Melhor max_depth: {melhor_d_pca} (acuracia CV: {melhor_acc_tree_pca:.4f})")

tree_pca = DecisionTreeClassifier(max_depth=melhor_d_pca, random_state=42)
tree_pca.fit(X_train_pca, y_train_pca)
y_pred_tree_pca = tree_pca.predict(X_test_pca)

acc_tree_pca = accuracy_score(y_test_pca, y_pred_tree_pca)
prec_tree_pca = precision_score(y_test_pca, y_pred_tree_pca, zero_division=0)
rec_tree_pca = recall_score(y_test_pca, y_pred_tree_pca, zero_division=0)
f1_tree_pca = f1_score(y_test_pca, y_pred_tree_pca, zero_division=0)

print(f"  Acuracia:  {acc_tree_pca:.4f}")
print(f"  Precisao:  {prec_tree_pca:.4f}")
print(f"  Recall:    {rec_tree_pca:.4f}")
print(f"  F1-Score:  {f1_tree_pca:.4f}")

resultados.append({'modelo': f'Arvore PCA (max_depth={melhor_d_pca})', 'acuracia': acc_tree_pca,
                   'precisao': prec_tree_pca, 'recall': rec_tree_pca, 'f1': f1_tree_pca})

# ================================================================
# PASSO 6 - MLP (Redes Neurais Artificiais)
# ================================================================
print("\n" + "=" * 60)
print("PASSO 6 - MLP (Multi-Layer Perceptron)")
print("=" * 60)
print("""
MLP eh uma rede neural com camadas de neuronios conectados.
Cada neuronio aplica uma funcao de ativacao (ReLU) nos dados
de entrada e passa pra proxima camada.

Hiperparametros principais:
- hidden_layer_sizes: numero de neuronios por camada
- max_iter: maximo de iteracoes (epocas)
- learning_rate_init: taxa de aprendizado

Arquitetura testada: duas camadas ocultas (100, 50) com ReLU.
""")

from sklearn.neural_network import MLPClassifier

# MLP nos dados completos
print("Treinando MLP (20 features)...")
mlp = MLPClassifier(
    hidden_layer_sizes=(100, 50),
    activation='relu',
    max_iter=1000,
    learning_rate_init=0.001,
    random_state=42,
    early_stopping=True
)

# Cross-validation
acc_mlp_cv = cross_val_score(mlp, X_train, y_train, cv=skf, scoring='accuracy').mean()
prec_mlp_cv = cross_val_score(mlp, X_train, y_train, cv=skf, scoring='precision').mean()
rec_mlp_cv = cross_val_score(mlp, X_train, y_train, cv=skf, scoring='recall').mean()
f1_mlp_cv = cross_val_score(mlp, X_train, y_train, cv=skf, scoring='f1').mean()

print(f"  Cross-Validation (10-fold):")
print(f"  Acuracia:  {acc_mlp_cv:.4f}")
print(f"  Precisao:  {prec_mlp_cv:.4f}")
print(f"  Recall:    {rec_mlp_cv:.4f}")
print(f"  F1-Score:  {f1_mlp_cv:.4f}")

# Teste final
mlp.fit(X_train, y_train)
y_pred_mlp = mlp.predict(X_test)

acc_mlp = accuracy_score(y_test, y_pred_mlp)
prec_mlp = precision_score(y_test, y_pred_mlp, zero_division=0)
rec_mlp = recall_score(y_test, y_pred_mlp, zero_division=0)
f1_mlp = f1_score(y_test, y_pred_mlp, zero_division=0)
cm_mlp = confusion_matrix(y_test, y_pred_mlp)

print(f"\n  Resultado no teste:")
print(f"  Acuracia:  {acc_mlp:.4f}")
print(f"  Precisao:  {prec_mlp:.4f}")
print(f"  Recall:    {rec_mlp:.4f}")
print(f"  F1-Score:  {f1_mlp:.4f}")
print(f"  Matriz de confusao:\n{cm_mlp}")

resultados.append({'modelo': 'MLP (100,50)', 'acuracia': acc_mlp,
                   'precisao': prec_mlp, 'recall': rec_mlp, 'f1': f1_mlp})

# MLP com PCA
print(f"\nTreinando MLP com PCA (12 componentes)...")
mlp_pca = MLPClassifier(
    hidden_layer_sizes=(50, 25),
    activation='relu',
    max_iter=1000,
    learning_rate_init=0.001,
    random_state=42,
    early_stopping=True
)

acc_mlp_pca_cv = cross_val_score(mlp_pca, X_train_pca, y_train_pca, cv=skf, scoring='accuracy').mean()
print(f"  Acuracia CV: {acc_mlp_pca_cv:.4f}")

mlp_pca.fit(X_train_pca, y_train_pca)
y_pred_mlp_pca = mlp_pca.predict(X_test_pca)

acc_mlp_pca = accuracy_score(y_test_pca, y_pred_mlp_pca)
prec_mlp_pca = precision_score(y_test_pca, y_pred_mlp_pca, zero_division=0)
rec_mlp_pca = recall_score(y_test_pca, y_pred_mlp_pca, zero_division=0)
f1_mlp_pca = f1_score(y_test_pca, y_pred_mlp_pca, zero_division=0)

print(f"  Acuracia:  {acc_mlp_pca:.4f}")
print(f"  Precisao:  {prec_mlp_pca:.4f}")
print(f"  Recall:    {rec_mlp_pca:.4f}")
print(f"  F1-Score:  {f1_mlp_pca:.4f}")

resultados.append({'modelo': 'MLP PCA (50,25)', 'acuracia': acc_mlp_pca,
                   'precisao': prec_mlp_pca, 'recall': rec_mlp_pca, 'f1': f1_mlp_pca})

# ================================================================
# RESUMO FINAL
# ================================================================
print("\n" + "=" * 60)
print("COMPARACAO FINAL DE TODOS OS MODELOS")
print("=" * 60)
print(f"\n{'Modelo':<30} {'Acuracia':>10} {'Precisao':>10} {'Recall':>10} {'F1':>10}")
print("-" * 72)
for r in resultados:
    print(f"{r['modelo']:<30} {r['acuracia']:>10.4f} {r['precisao']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f}")
