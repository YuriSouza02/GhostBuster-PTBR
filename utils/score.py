"""
Avaliação de modelos com validação cruzada estratificada e validação cruzada aninhada (nested CV).

Fornece funções para estimar o desempenho preditivo de features com proteção contra
vazamento de dados (data leakage) e detecção de não-convergência do otimizador.
"""

import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def k_fold_score(X, labels, indices=None, k=5, precision=10, max_iter=5000, tol=1e-4):
    """
    Calcula a acurácia média do modelo utilizando validação cruzada k-fold estratificada,
    com ajuste de parâmetros do otimizador para forçar convergência e aviso explícito
    caso o modelo não converge.
    """
    if indices is None:
        indices = np.arange(X.shape[0])

    X_subset = X[indices]
    labels_subset = labels[indices]

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    score_sum = 0
    for train_idx, test_idx in skf.split(X_subset, labels_subset):
        model = LogisticRegression(C=10, max_iter=max_iter, tol=tol)
        model.fit(X_subset[train_idx], labels_subset[train_idx])

        if not model.converged_:
            warnings.warn(
                f"LogisticRegression não convergiu em um fold (n_iter_={model.n_iter_}, "
                f"max_iter={max_iter}). Considere aumentar max_iter ou verificar o escalonamento dos dados."
            )

        score_sum += model.score(X_subset[test_idx], labels_subset[test_idx])

    return round(score_sum / k, precision)


def nested_cv_score(X, labels, indices=None, k_outer=5, k_inner=5, precision=10, max_iter=5000, tol=1e-4):
    """
    Calcula o desempenho do modelo utilizando validação cruzada aninhada (nested CV).

    O loop externo estima o desempenho de generalização, enquanto o loop interno
    seleciona as melhores features (forward selection). Isso evita vazamento de dados
    (data leakage) porque a seleção de features é feita exclusivamente nos dados de treino
    de cada fold externo, sem contato com os dados de teste daquele fold.

    Retorna a acurácia média do loop externo.
    """
    if indices is None:
        indices = np.arange(X.shape[0])

    X_subset = X[indices]
    labels_subset = labels[indices]

    outer_cv = StratifiedKFold(n_splits=k_outer, shuffle=True, random_state=42)
    outer_scores = []

    for train_idx, test_idx in outer_cv.split(X_subset, labels_subset):
        X_train_outer = X_subset[train_idx]
        y_train_outer = labels_subset[train_idx]
        X_test_outer = X_subset[test_idx]
        y_test_outer = labels_subset[test_idx]

        # Loop interno: seleção de features apenas nos dados de treino do fold externo
        inner_cv = StratifiedKFold(n_splits=k_inner, shuffle=True, random_state=42)

        def evaluate_subset(feature_cols):
            scores = []
            for inner_train, inner_val in inner_cv.split(X_train_outer, y_train_outer):
                model = LogisticRegression(C=10, max_iter=max_iter, tol=tol)
                model.fit(X_train_outer[inner_train][:, feature_cols], y_train_outer[inner_train])
                scores.append(model.score(X_train_outer[inner_val][:, feature_cols], y_train_outer[inner_val]))
            return np.mean(scores)

        # Forward selection simples no loop interno
        available = list(range(X_train_outer.shape[1]))
        selected = []
        best_score = 0.0

        while available:
            candidate_scores = []
            for feat in available:
                score = evaluate_subset(selected + [feat])
                candidate_scores.append((score, feat))
            candidate_scores.sort(reverse=True)
            if candidate_scores[0][0] > best_score:
                best_score = candidate_scores[0][0]
                selected.append(candidate_scores[0][1])
                available.remove(candidate_scores[0][1])
            else:
                break

        # Treina com as features selecionadas no treino externo e avalia no teste externo
        if len(selected) == 0:
            model = LogisticRegression(C=10, max_iter=max_iter, tol=tol)
            model.fit(X_train_outer, y_train_outer)
            outer_scores.append(model.score(X_test_outer, y_test_outer))
        else:
            model = LogisticRegression(C=10, max_iter=max_iter, tol=tol)
            model.fit(X_train_outer[:, selected], y_train_outer)
            outer_scores.append(model.score(X_test_outer[:, selected], y_test_outer))

    return round(np.mean(outer_scores), precision)