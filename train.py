"""
Diretório: raiz | Arquivo: train.py
Propósito: Treina o classificador de detecção de textos gerados por IA, incluindo carregamento de dados, extração de características, normalização, treinamento de Regressão Logística calibrada e salvação do modelo.
"""

import os
import argparse
import math
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from tabulate import tabulate

from utils.featurize import normalize, t_featurize, select_features
from utils.symbolic import get_all_logprobs, get_exp_featurize
from utils.symbolic import generate_symbolic_data
from utils.load import (
    get_generate_dataset,
    Dataset,
    labels_from_path_or_file,
    get_bert_tokenizer,
    load_trigram_model,
    load_best_features,
)


def resolve_existing_dir(candidate, *fallbacks):
    """
    O que faz: Retorna o primeiro diretório existente entre o candidato e os fallbacks fornecidos.
    Por que faz: Fornece resolução flexível de caminhos de diretório com fallback para valores padrão.
    """
    if os.path.isdir(candidate):
        return candidate
    for fb in fallbacks:
        if os.path.isdir(fb):
            return fb
    return candidate


def get_featurized_data(generate_dataset_fn, best_features, tokenizer, trigram_model):
    """
    O que faz: Extrai e concatena features de texto padrão com features simbólicas de log-probabilidade.
    Por que faz: Combina características de tokenização padrão com características simbólicas de modelos de linguagem para formar o vetor final de entrada do classificador.
    """
    t_data = generate_dataset_fn(t_featurize)

    llama3, sabia, trigram, unigram = get_all_logprobs(
        generate_dataset_fn, trigram=trigram_model, tokenizer=tokenizer
    )

    vector_map = {
        "llama3-logprobs": lambda file: llama3[file],
        "sabia-logprobs": lambda file: sabia[file],
        "trigram-logprobs": lambda file: trigram[file],
        "unigram-logprobs": lambda file: unigram[file],
    }
    exp_featurize = get_exp_featurize(best_features, vector_map)
    exp_data = generate_dataset_fn(exp_featurize)

    return np.concatenate([t_data, exp_data], axis=1)


def main():
    """
    O que faz: Função principal de treinamento. Carrega dados externos, extrai características, normaliza, treina o classificador de Regressão Logística calibrada e salva o modelo.
    Por que faz: Fornece o ponto de entrada de treinamento do classificador de IA vs Humano, sempre utilizando separação treino/teste.
    """
    parser = argparse.ArgumentParser(description="Treinamento do classificador de IA vs Humano")
    parser.add_argument(
        "--human_dir",
        type=str,
        default="data/human",
        help="Caminho da pasta contendo textos humanos (externos).",
    )
    parser.add_argument(
        "--ia_dir",
        type=str,
        default="data/IA",
        help="Caminho da pasta contendo textos gerados por IA (externos).",
    )
    parser.add_argument(
        "--labels_file",
        type=str,
        default=None,
        help="Caminho para arquivo CSV/JSON com rótulos explícitos (file_path,label). "
             "Se omitido, os rótulos são inferidos pelo caminho do arquivo.",
    )
    parser.add_argument(
        "--perform_feature_selection",
        action="store_true",
        help="Executa seleção de características simbólicas.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Semente aleatória para reprodutibilidade.",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    human_dir = resolve_existing_dir(args.human_dir, "data/human")
    ia_dir = resolve_existing_dir(args.ia_dir, "data/IA")

    if not os.path.isdir(human_dir):
        print(f"Erro: diretório de humanos não encontrado: {human_dir}")
        return
    if not os.path.isdir(ia_dir):
        print(f"Erro: diretório de IA não encontrado: {ia_dir}")
        return

    textos_dataset = [
        Dataset("normal", human_dir),
        Dataset("normal", ia_dir),
    ]
    generate_dataset_fn = get_generate_dataset(*textos_dataset)

    all_files = generate_dataset_fn(lambda f: f, verbose=False)

    labels = labels_from_path_or_file(all_files, args.labels_file)
    labels = np.asarray(labels, dtype=np.int64)

    indeterminados = sum(1 for l in labels if l == -1)
    if indeterminados > 0:
        print(
            f"Aviso: {indeterminados} arquivo(s) não puderam ser rotulados "
            f"(não contém 'human', 'ia' ou 'ai' no caminho)."
        )

    indices = np.arange(len(labels))
    np.random.shuffle(indices)
    train_idx, test_idx = (
        indices[: math.floor(0.8 * len(indices))],
        indices[math.floor(0.8 * len(indices)) :],
    )

    print(f"Total de arquivos: {len(labels)}")
    print(f"Rótulos Positivos (IA): {sum(labels[indices])} / Total: {len(indices)}")
    print(f"Treino: {len(train_idx)} | Teste: {len(test_idx)}")

    best_features = []
    if args.perform_feature_selection:
        print("Gerando dados simbólicos para seleção de características...")
        generate_symbolic_data(
            generate_dataset_fn,
            max_depth=3,
            output_file="results/symbolic_data_ai",
            verbose=True,
        )

        exp_to_data = joblib.load("results/symbolic_data_ai")
        best_features = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train_idx
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features.txt", "w", encoding="utf-8") as f:
            for feat in best_features:
                f.write(feat + "\n")
        with open("results/best_features_four.txt", "w", encoding="utf-8") as f:
            for feat in best_features:
                f.write(feat + "\n")
        print(f"Melhores features salvas em results/best_features.txt ({len(best_features)} features)")
    else:
        best_features = load_best_features(
            candidates=[
                "results/best_features.txt",
                "results/best_features_four.txt",
                "model/features.txt",
            ],
            verbose=True,
        )

    print("Carregando tokenizador (BERTimbau) e modelo de trigramas em português...")
    tokenizer = get_bert_tokenizer().encode
    trigram_model = load_trigram_model()

    data, mu, sigma = normalize(
        get_featurized_data(generate_dataset_fn, best_features, tokenizer, trigram_model),
        ret_mu_sigma=True,
    )

    print(f"Shape dos dados: {data.shape}")
    print(f"Melhores features: {best_features}")

    base = LogisticRegression()
    model = CalibratedClassifierCV(base, cv=5)

    model.fit(data[train_idx], labels[train_idx])
    print("Modelo treinado no split de treino.")

    os.makedirs("model", exist_ok=True)
    with open("model/features.txt", "w", encoding="utf-8") as f:
        for feat in best_features:
            f.write(feat + "\n")
    joblib.dump(model, "model/model")
    joblib.dump(mu, "model/mu")
    joblib.dump(sigma, "model/sigma")

    print("Modelo salvo em model/")

    predictions = model.predict(data[test_idx])
    probs = model.predict_proba(data[test_idx])[:, 1]

    result_table = [
        ["F1", "Acurácia", "AUC"],
        [
            round(f1_score(labels[test_idx], predictions), 3),
            round(accuracy_score(labels[test_idx], predictions), 3),
            round(roc_auc_score(labels[test_idx], probs), 3),
        ],
    ]
    print("\nAvaliação no conjunto de teste:")
    print(tabulate(result_table, headers="firstrow", tablefmt="grid"))


if __name__ == "__main__":
    main()
