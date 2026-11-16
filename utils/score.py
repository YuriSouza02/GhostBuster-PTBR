"""
Modificações:
1. Remoção da dependência desnecessária e pesada do PyTorch (torch.utils.data.random_split).
2. Implementação do StratifiedKFold (scikit-learn) para garantir balanceamento de classes (Humano vs IA) em cada split.
3. Fixação do random_state para garantir a reprodutibilidade da seleção de features.
4. Tradução para o português.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def k_fold_score(X, labels, indices=None, k=8, precision=10):
    """
    Calcula a acurácia média do modelo utilizando validação cruzada k-fold estratificada.
    Usado principalmente para avaliar o poder preditivo de uma combinação de features.
    """
    if indices is None:
        indices = np.arange(X.shape[0])

    # Filtra os dados com base nos índices fornecidos
    X_subset = X[indices]
    labels_subset = labels[indices]

    # StratifiedKFold mantém a mesma proporção de textos de IA e Humanos em todas as fatias
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    score_sum = 0
    # Treina e avalia o modelo em cada fold
    for train_idx, test_idx in skf.split(X_subset, labels_subset):
        model = LogisticRegression(C=10, penalty="l2", max_iter=1000)
        model.fit(X_subset[train_idx], labels_subset[train_idx])

        score_sum += model.score(X_subset[test_idx], labels_subset[test_idx])

    return round(score_sum / k, precision)