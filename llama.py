"""
Modificações:
1. Substituição do corpus Brown para ao português (BERTimbau).
2. Unificação de Datasets.
3. Lógica de Rotulação Atualizada para identificar a classe positiva (IA).
4. Substituição da chamada 'llama-7b' por modelos com forte domínio em português (llama3 e sabia) para extração de log-probabilidades.
5. Remoção de Validações não vamos mais usar.
6. Suporte a textos humanos e sintéticos fornecidos externamente (pastas data/textos/human e data/textos/IA).
7. Rotulagem agora utiliza label_from_path() de utils.load, com aviso para arquivos cujos rótulos não puderam ser determinados.
8. Remoção de imports duplicados.
"""

import os
import argparse
import math
import numpy as np
import tqdm
import dill as pickle
from collections import defaultdict
from transformers import AutoTokenizer

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from sklearn.calibration import CalibratedClassifierCV
from tabulate import tabulate

from utils.featurize import convert_file_to_logprob_file, get_logprobs
from utils.featurize import select_features, normalize
from utils.symbolic import vec_functions, scalar_functions
from utils.load import Dataset, get_generate_dataset, label_from_path
from utils.n_gram import TrigramBackoff

human_dir = "data/human"
ia_dir = "data/IA"

textos_dataset = [
    Dataset("normal", human_dir),
    Dataset("normal", ia_dir),
]

best_features = [
    "trigram-logprobs v-add unigram-logprobs v-> llama3-logprobs s-var",
    "trigram-logprobs v-div unigram-logprobs v-div trigram-logprobs s-avg-top-25",
    "unigram-logprobs v-mul sabia-logprobs s-avg",
    "trigram-logprobs v-mul unigram-logprobs v-div trigram-logprobs s-avg",
    "trigram-logprobs v-< unigram-logprobs v-mul llama3-logprobs s-avg-top-25",
    "trigram-logprobs v-mul unigram-logprobs v-sub sabia-logprobs s-min",
    "trigram-logprobs v-mul unigram-logprobs s-avg",
    "trigram-logprobs v-< unigram-logprobs v-sub llama3-logprobs s-avg",
    "trigram-logprobs v-> unigram-logprobs v-add sabia-logprobs s-avg",
    "trigram-logprobs v-div sabia-logprobs v-div trigram-logprobs s-min",
]

vectors = ["llama3-logprobs", "sabia-logprobs", "unigram-logprobs", "trigram-logprobs"]

tokenizer = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased").encode

if os.path.exists("model/trigram_model_pt.pkl"):
    trigram = pickle.load(open("model/trigram_model_pt.pkl", "rb"), pickle.HIGHEST_PROTOCOL)
else:
    trigram = TrigramBackoff([])

vec_combinations = defaultdict(list)
for vec1 in range(len(vectors)):
    for vec2 in range(vec1):
        for func in vec_functions:
            if func != "v-div":
                vec_combinations[vectors[vec1]].append(f"{func} {vectors[vec2]}")

for vec1 in vectors:
    for vec2 in vectors:
        if vec1 != vec2:
            vec_combinations[vec1].append(f"v-div {vec2}")


def get_words(exp):
    """
    Divide uma expressão simbólica em palavras/operadores individuais para processamento.
    """
    return exp.split(" ")


def backtrack_functions(max_depth=2):
    """
    Gera recursivamente todas as combinações simbólicas possíveis de funções vetoriais e escalares até uma profundidade máxima.
    """
    def helper(prev, depth):
        if depth >= max_depth:
            return []

        all_funcs = []
        prev_word = get_words(prev)[-1]

        for func in scalar_functions:
            all_funcs.append(f"{prev} {func}")

        for comb in vec_combinations[prev_word]:
            all_funcs += helper(f"{prev} {comb}", depth + 1)

        return all_funcs

    ret = []
    for vec in vectors:
        ret += helper(vec, 0)
    return ret


def score_ngram(doc, model, tokenizer_fn, n=3):
    """
    Calcula e retorna o vetor de probabilidades n-gram para o documento utilizando o modelo de n-gramas fornecido.
    """
    scores = []
    tokens = tokenizer_fn(doc.strip()) if hasattr(tokenizer_fn, "__call__") else tokenizer_fn
    if isinstance(tokens, dict) and "input_ids" in tokens:
        tokens = tokens["input_ids"]

    if len(tokens) < n:
        return np.array([0.0])

    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i : i + n])
        if hasattr(model, "n_gram_probability"):
            scores.append(model.n_gram_probability(gram))
        else:
            scores.append(0.0)

    return np.array(scores)


def get_all_logprobs(
    generate_dataset,
    preprocess=lambda x: x.strip(),
    verbose=True,
    trigram=None,
    tokenizer=None,
    num_tokens=2047,
):
    """
    Carrega e calcula as log-probabilidades dos modelos de IA em português (llama3, sabia) e dos modelos n-gram para cada documento do dataset.
    """
    llama3_logprobs, sabia_logprobs = {}, {}
    trigram_logprobs, unigram_logprobs = {}, {}

    if verbose:
        print("Carregando logprobs na memória...")

    file_names = generate_dataset(lambda file: file, verbose=False)
    to_iter = tqdm.tqdm(file_names) if verbose else file_names

    for file in to_iter:
        if "logprobs" in file:
            continue

        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            doc = preprocess(f.read())

        llama3_logprobs[file] = get_logprobs(convert_file_to_logprob_file(file, "llama3"))[:num_tokens]
        sabia_logprobs[file] = get_logprobs(convert_file_to_logprob_file(file, "sabia"))[:num_tokens]

        if trigram is not None:
            trigram_logprobs[file] = score_ngram(doc, trigram, tokenizer, n=3)[:num_tokens]
            base_model = getattr(trigram, "base", trigram)
            unigram_logprobs[file] = score_ngram(doc, base_model, tokenizer, n=1)[:num_tokens]
        else:
            n_tokens = len(llama3_logprobs[file]) if len(llama3_logprobs[file]) > 0 else 10
            trigram_logprobs[file] = np.zeros(n_tokens)
            unigram_logprobs[file] = np.zeros(n_tokens)

    return llama3_logprobs, sabia_logprobs, trigram_logprobs, unigram_logprobs


def get_exp_featurize(best_features, vector_map):
    """
    Retorna uma função utilitária para calcular o vetor de características simbólicas com base na lista das melhores características selecionadas.
    """
    def calc_features(file, exp):
        exp_tokens = get_words(exp)
        curr = vector_map[exp_tokens[0]](file)

        for i in range(1, len(exp_tokens)):
            if exp_tokens[i] in vec_functions:
                next_vec = vector_map[exp_tokens[i + 1]](file)
                curr = vec_functions[exp_tokens[i]](curr, next_vec)
            elif exp_tokens[i] in scalar_functions:
                return scalar_functions[exp_tokens[i]](curr)

    def exp_featurize(file):
        return np.array([calc_features(file, exp) for exp in best_features])

    return exp_featurize


def main():
    """
    Função principal que orquestra os pipelines de seleção de características e de classificação/avaliação do modelo em português.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_select", action="store_true")
    parser.add_argument("--classify", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    np.random.seed(args.seed)

    all_funcs = backtrack_functions(max_depth=3)

    generate_dataset_fn = get_generate_dataset(*textos_dataset)
    labels = generate_dataset_fn(label_from_path)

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