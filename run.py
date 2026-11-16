"""
Modificações:
1. Unificação dos datasets.
2. Atualização da lógica de rotulação utilizando modelos avançados focados no português (LLaMA-3 e Sabiá).
3. Substituição do tokenizador padrão pelo 'AutoTokenizer' focado no português (BERTimbau).
4. Correção do carregamento global de arquivos ("best_features" e "trigram_model") movendo-os para dentro da execução segura.
5. Suporte a textos humanos e sintéticos fornecidos externamente via argumentos --human_dir, --ia_dir e --ai_dir (padrão: data/textos/human e data/textos/IA).
6. Rotulagem agora utiliza label_from_path() de utils.load, suportando nomes de pasta 'human', 'ia', 'ai' e 'IA', com aviso para arquivos indeterminados.
7. Remoção da dependência de geração interna de dados (OpenAI). Os textos devem já existir em disco.
8. Salvamento do modelo, mu, sigma e features.txt agora ocorre sempre após o treinamento, independentemente da flag --train_on_all_data.
9. Adição de verificação de existência dos diretórios de dados com avisos caso não sejam encontrados.
10. run.py focado em validação; treinamento dedicado está em train.py.
"""

import os
import argparse
import math
import numpy as np
import dill as pickle
from transformers import AutoTokenizer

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
    label_from_path,
)


def resolve_existing_dir(candidate, *fallbacks):
    """Retorna o primeiro diretório existente entre o candidato e os fallbacks."""
    if os.path.isdir(candidate):
        return candidate
    for fb in fallbacks:
        if os.path.isdir(fb):
            return fb
    return candidate


def get_featurized_data(generate_dataset_fn, best_features, tokenizer, trigram_model):
    """
    Extrai e concatena features de texto padrão com features simbólicas de log-probabilidade.
    Utiliza as distribuições de probabilidade geradas por modelos de linguagem otimizados
    para o português (llama3 e sabia) e também as probabilidades de modelos n-gram (trigramas e unigramas).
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
    Função principal que orquestra o pipeline de treinamento para os datasets.
    Lida com a extração de dados simbólicos, seleção e filtragem das melhores características baseadas
    nas probabilidades dos modelos, divisão do conjunto de dados, normalização e treinamento
    final do classificador de regressão logística.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate_symbolic_data", action="store_true")
    parser.add_argument("--generate_symbolic_data_four", action="store_true")

    parser.add_argument("--perform_feature_selection", action="store_true")
    parser.add_argument("--perform_feature_selection_one", action="store_true")
    parser.add_argument("--perform_feature_selection_two", action="store_true")
    parser.add_argument("--perform_feature_selection_four", action="store_true")

    parser.add_argument("--perform_feature_selection_only_sabia", action="store_true")
    parser.add_argument("--perform_feature_selection_no_llama", action="store_true")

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
    parser.add_argument("--ai_dir", type=str, default=None, help="Alias para --ia_dir (compatibilidade com pasta 'ai').")

    parser.add_argument("--train_on_all_data", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # Resolve os diretórios de dados
    human_dir = resolve_existing_dir(args.human_dir, "data/human")
    raw_ia = args.ai_dir if args.ai_dir else args.ia_dir
    ia_dir = resolve_existing_dir(raw_ia, "data/IA")

    np.random.seed(args.seed)

    result_table = [["F1", "Accuracy", "AUC"]]

    # Verifica se os diretórios existem
    if not os.path.isdir(human_dir):
        print(f"Aviso: diretório de humanos não encontrado: {human_dir}")
    if not os.path.isdir(ia_dir):
        print(f"Aviso: diretório de IA não encontrado: {ia_dir}")

    textos_dataset = [
        Dataset("normal", human_dir),
        Dataset("normal", ia_dir),
    ]
    generate_dataset_fn = get_generate_dataset(*textos_dataset)

    if args.generate_symbolic_data:
        generate_symbolic_data(
            generate_dataset_fn,
            max_depth=3,
            output_file="symbolic_data_ai",
            verbose=True,
        )

        t_data = generate_dataset_fn(t_featurize)
        pickle.dump(t_data, open("t_data", "wb"))

    if args.generate_symbolic_data_four:
        generate_symbolic_data(
            generate_dataset_fn,
            max_depth=4,
            output_file="symbolic_data_ai_four",
            verbose=True,
        )

        t_data = generate_dataset_fn(t_featurize)
        pickle.dump(t_data, open("t_data", "wb"))

    # Rotulagem: 0 = humano, 1 = IA, baseada no caminho do arquivo
    labels = generate_dataset_fn(label_from_path)

    # Verifica se há rótulos indeterminados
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

    print("Divisão Treino/Teste", train, test)
    print("Tamanho do Treino:", len(train), "Tamanho da Validação:", len(test))
    print(f"Rótulos Positivos (IA): {sum(labels[indices])}, Rótulos Totais: {len(indices)}")

    if args.perform_feature_selection:
        exp_to_data = pickle.load(open("symbolic_data_ai", "rb"))
        best_features = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features_three.txt", "w") as f:
            for feat in best_features:
                f.write(feat + "\n")

    if args.perform_feature_selection_two:
        old_exp_to_data = pickle.load(open("symbolic_data_ai", "rb"))

        exp_to_data = {}
        for key in old_exp_to_data:
            if len(key.split(" ")) <= 4:
                exp_to_data[key] = old_exp_to_data[key]

        best_features = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features_two.txt", "w") as f:
            for feat in best_features:
                f.write(feat + "\n")

    if args.perform_feature_selection_one:
        old_exp_to_data = pickle.load(open("symbolic_data_ai", "rb"))

        exp_to_data = {}
        for key in old_exp_to_data:
            if len(key.split(" ")) <= 2:
                exp_to_data[key] = old_exp_to_data[key]

        best_features = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features_one.txt", "w") as f:
            for feat in best_features:
                f.write(feat + "\n")

    if args.perform_feature_selection_four:
        exp_to_data = pickle.load(open("symbolic_data_ai_four", "rb"))

        best_features = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features_four.txt", "w") as f:
            for feat in best_features:
                f.write(feat + "\n")

    if args.perform_feature_selection_no_llama:
        old_exp_to_data = pickle.load(open("symbolic_data_ai", "rb"))

        exp_to_data = {}
        for key in old_exp_to_data:
            if "sabia" not in key and "llama3" not in key:
                exp_to_data[key] = old_exp_to_data[key]

        best_features = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features_no_llama.txt", "w") as f:
            for feat in best_features:
                f.write(feat + "\n")

    if args.perform_feature_selection_only_sabia:
        old_exp_to_data = pickle.load(open("symbolic_data_ai", "rb"))

        exp_to_data = {}
        for key in old_exp_to_data:
            if "llama3" not in key:
                exp_to_data[key] = old_exp_to_data[key]

        best_features = select_features(
            exp_to_data, labels, verbose=True, to_normalize=True, indices=train
        )

        os.makedirs("results", exist_ok=True)
        with open("results/best_features_only_sabia.txt", "w") as f:
            for feat in best_features:
                f.write(feat + "\n")

    best_features = []
    for feat_file in [
        "results/best_features_four.txt",
        "results/best_features.txt",
        "results/best_features_three.txt",
        "model/features.txt",
    ]:
        if os.path.exists(feat_file):
            with open(feat_file, encoding="utf-8") as f:
                best_features = [line.strip() for line in f if line.strip()]
            if best_features:
                print(f"Usando features salvas de {feat_file}: {len(best_features)} features")
                break

    if not best_features:
        print(
            "AVISO: Nenhum arquivo de features encontrado e nenhuma seleção executada. "
            "Treinando com APENAS as 8 características manuais (sem features simbólicas). "
            "Para usar features simbólicas, execute com --perform_feature_selection ou "
            "gere results/best_features_*.txt primeiro."
        )

    print("Carregando tokenizador (BERTimbau) e modelo de trigramas em português...")
    tokenizer = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased").encode
    
    if os.path.exists("model/trigram_model_pt.pkl"):
        trigram_model = pickle.load(open("model/trigram_model_pt.pkl", "rb"), pickle.HIGHEST_PROTOCOL)
    else:
        trigram_model = None

    data, mu, sigma = normalize(
        get_featurized_data(generate_dataset_fn, best_features, tokenizer, trigram_model), ret_mu_sigma=True
    )
    
    print(f"Melhores Features: {best_features}")
    print(f"Shape dos Dados: {data.shape}")

    base = LogisticRegression()
    model = CalibratedClassifierCV(base, cv=5)

    # Treina o modelo (em todos os dados ou apenas no split de treino)
    if args.train_on_all_data:
        model.fit(data, labels)
        print("Modelo treinado em todos os dados.")
    else:
        model.fit(data[train], labels[train])
        print("Modelo treinado apenas no split de treino.")

    # Sempre salva o modelo, mu, sigma e features para uso pelo classify.py
    os.makedirs("model", exist_ok=True)
    with open("model/features.txt", "w", encoding="utf-8") as f:
        for feat in best_features:
            f.write(feat + "\n")
    pickle.dump(model, open("model/model", "wb"))
    pickle.dump(mu, open("model/mu", "wb"))
    pickle.dump(sigma, open("model/sigma", "wb"))

    print("Modelo salvo em model/")

    predictions = model.predict(data[test])
    probs = model.predict_proba(data[test])[:, 1]

    result_table.append(
        [
            round(f1_score(labels[test], predictions), 3),
            round(accuracy_score(labels[test], predictions), 3),
            round(roc_auc_score(labels[test], probs), 3),
        ]
    )

    print(tabulate(result_table, headers="firstrow", tablefmt="grid"))


if __name__ == "__main__":
    main()