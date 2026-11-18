"""
Diretório: raiz | Arquivo: llama.py
Propósito: Orquestra a seleção de características simbólicas e a avaliação/classificação do modelo de detecção de textos gerados por IA em português.
"""

import os
import argparse
import math

import numpy as np
import tqdm

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from tabulate import tabulate

from utils.featurize import normalize, select_features
from utils.symbolic import (
    vec_functions,
    scalar_functions,
    get_words,
    backtrack_functions,
    get_all_logprobs,
    get_exp_featurize,
)
from utils.load import Dataset, get_generate_dataset, label_from_path
from utils.n_gram import TrigramBackoff
from utils.symbolic import _get_bertimbau_tokenizer
from utils.load import load_trigram_model

human_dir = "data/human"
ia_dir = "data/IA"

textos_dataset = [
    Dataset("normal", human_dir),
    Dataset("normal", ia_dir),
]


def main():
    """
    O que faz: Orquestra os pipelines de seleção de características e de classificação/avaliação do modelo em português.
    Por que faz: Fornece a interface de linha de comando para seleção de features e avaliação do classificador de IA.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_select", action="store_true")
    parser.add_argument("--classify", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)

    tokenizer = _get_bertimbau_tokenizer()
    trigram = load_trigram_model()

    all_funcs = backtrack_functions(max_depth=3)

    generate_dataset_fn = get_generate_dataset(*textos_dataset)
    labels = generate_dataset_fn(label_from_path)
    labels = np.asarray(labels, dtype=np.int64)

    indeterminados = sum(1 for l in labels if l == -1)
    if indeterminados > 0:
        print(
            f"Aviso: {indeterminados} arquivo(s) não puderam ser rotulados "
            f"(não contém 'human', 'ia' ou 'ai' no caminho)."
        )

    indices = np.arange(len(labels))
    np.random.shuffle(indices)

    train, test = (
        indices[: math.floor(0.8 * len(indices))],
        indices[math.floor(0.8 * len(indices)) :],
    )

    print("Divisão Treino/Teste:", train, test)
    print(f"Tamanho Treino: {len(train)} | Tamanho Teste: {len(test)}")
    print(f"Rótulos Positivos (IA): {sum(labels[indices])} / Total: {len(indices)}")

    if args.feature_select:
        (
            llama3_logprobs,
            sabia_logprobs,
            trigram_logprobs,
            unigram_logprobs,
        ) = get_all_logprobs(
            generate_dataset_fn,
            verbose=True,
            tokenizer=tokenizer,
            trigram=trigram,
        )

        vector_map = {
            "llama3-logprobs": lambda file: llama3_logprobs[file],
            "sabia-logprobs": lambda file: sabia_logprobs[file],
            "trigram-logprobs": lambda file: trigram_logprobs[file],
            "unigram-logprobs": lambda file: unigram_logprobs[file],
        }

        def calc_features(file, exp):
            exp_tokens = get_words(exp)
            curr = vector_map[exp_tokens[0]](file)

            for i in range(1, len(exp_tokens)):
                if exp_tokens[i] in vec_functions:
                    next_vec = vector_map[exp_tokens[i + 1]](file)
                    curr = vec_functions[exp_tokens[i]](curr, next_vec)
                elif exp_tokens[i] in scalar_functions:
                    return scalar_functions[exp_tokens[i]](curr)

        print("Preparando conjunto de características simbólicas (exp_to_data)...")
        exp_to_data = {}
        for exp in tqdm.tqdm(all_funcs):
            exp_to_data[exp] = generate_dataset_fn(
                lambda file: calc_features(file, exp)
            ).reshape(-1, 1)

        best_selected = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features_four.txt", "w", encoding="utf-8") as f:
            for feat in best_selected:
                f.write(feat + "\n")

    if args.classify:
        best_features_path = "results/best_features_four.txt"
        if os.path.exists(best_features_path):
            with open(best_features_path, encoding="utf-8") as _f:
                best_features = [line.strip() for line in _f if line.strip()]
        else:
            print(f"Aviso: {best_features_path} não encontrado. Execute --feature_select primeiro.")
            return

        (
            llama3_logprobs,
            sabia_logprobs,
            trigram_logprobs,
            unigram_logprobs,
        ) = get_all_logprobs(
            generate_dataset_fn,
            verbose=True,
            tokenizer=tokenizer,
            trigram=trigram,
        )

        vector_map = {
            "llama3-logprobs": lambda file: llama3_logprobs[file],
            "sabia-logprobs": lambda file: sabia_logprobs[file],
            "trigram-logprobs": lambda file: trigram_logprobs[file],
            "unigram-logprobs": lambda file: unigram_logprobs[file],
        }

        exp_featurize_fn = get_exp_featurize(best_features, vector_map)
        data = generate_dataset_fn(exp_featurize_fn)
        data = normalize(data)

        base_model = LogisticRegression()
        model = CalibratedClassifierCV(base_model, cv=5)
        model.fit(data[train], labels[train])

        predictions = model.predict(data[test])
        probs = model.predict_proba(data[test])[:, 1]

        result_table = [
            ["F1", "Acurácia", "AUC"],
            [
                round(f1_score(labels[test], predictions), 3),
                round(accuracy_score(labels[test], predictions), 3),
                round(roc_auc_score(labels[test], probs), 3),
            ],
        ]

        print("\nResultados da Avaliação em Português:")
        print(tabulate(result_table, headers="firstrow", tablefmt="grid"))


if __name__ == "__main__":
    main()