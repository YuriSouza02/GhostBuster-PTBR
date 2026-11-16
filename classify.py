"""
Modificações:
1. Remoção da API da OpenAI para rodar inferência puramente local.
2. Tokenizador para Português BERTimbau (apenas para score_ngram / trigramas).
3. Atualização dos Modelos de Probabilidade (llama3 e sabia).
4. Substituição do treinamento dinâmico pelo carregamento do arquivo estático.
5. Unificação da lista de features com o treinamento (model/features.txt), com fallback para results/best_features_four.txt e lista padrão de 10 features alinhada com llama.py.
6. Geração automática de logprobs ausentes usando modelos locais (LLaMA-3 e Sabiá) quando disponíveis.
7. Proteção contra divisão por zero na normalização (sigma_safe).
8. Verificação de existência dos arquivos do modelo (model/model, model/mu, model/sigma) com erro claro caso não estejam treinados.
9. Validação de compatibilidade de número de features entre inferência e modelo treinado.
10. Uso de data.reshape(1, -1) padrão sklearn em vez de reshape(-1, 1).T.
11. Tratamento de exceções (FileNotFoundError, ValueError) com mensagens claras e sys.exit(1).
12. CORREÇÃO CRÍTICA: Modelos Causal LM (LLaMA-3/Sabiá) usam SEUS PRÓPRIOS tokenizadores
    para gerar logprobs, NÃO o BERTimbau. O BERTimbau é mantido apenas para trigramas.
"""

import os
import argparse
import sys
import numpy as np
import dill as pickle
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils.featurize import (
    normalize,
    t_featurize_logprobs,
    score_ngram,
    convert_file_to_logprob_file,
    get_logprobs,
)
from utils.symbolic import get_words, vec_functions, scalar_functions
from utils.write_logprobs import write_logprobs

# Tokenizador BERTimbau usado APENAS para trigramas/score_ngram
bert_tokenizer = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")

# Modelos locais opcionais para gerar logprobs na hora da inferência
_llama3_model = None
_sabia_model = None
_llama3_tokenizer = None
_sabia_tokenizer = None

if os.path.exists("model/trigram_model_pt.pkl"):
    trigram_model = pickle.load(open("model/trigram_model_pt.pkl", "rb"), pickle.HIGHEST_PROTOCOL)
else:
    trigram_model = None


def _load_local_model_and_tokenizer(model_name):
    """Carrega um modelo Causal LM local (LLaMA-3 ou Sabiá) e SEU tokenizador nativo."""
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        model.eval()
        return model, tokenizer
    except Exception as e:
        print(f"Aviso: não foi possível carregar o modelo {model_name}: {e}")
        return None, None


def _ensure_logprobs(file_path):
    """
    Garante que os arquivos de logprobs existam para o arquivo dado.
    Tenta gerá-los usando modelos locais se estiverem disponíveis.
    Cada modelo usa SEU PRÓPRIO tokenizador nativo (não o BERTimbau).
    """
    global _llama3_model, _sabia_model, _llama3_tokenizer, _sabia_tokenizer

    llama3_file = convert_file_to_logprob_file(file_path, "llama3")
    sabia_file = convert_file_to_logprob_file(file_path, "sabia")

    if not os.path.exists(llama3_file) or not os.path.exists(sabia_file):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            doc = f.read().strip()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not os.path.exists(llama3_file):
            if _llama3_model is None:
                _llama3_model, _llama3_tokenizer = _load_local_model_and_tokenizer(
                    "meta-llama/Meta-Llama-3-8B"
                )
            if _llama3_model is not None and _llama3_tokenizer is not None:
                print("Gerando logprobs LLaMA-3 para o texto de entrada...")
                write_logprobs(doc, llama3_file, _llama3_model, _llama3_tokenizer)

        if not os.path.exists(sabia_file):
            if _sabia_model is None:
                _sabia_model, _sabia_tokenizer = _load_local_model_and_tokenizer(
                    "saber/sabia-7b"
                )
            if _sabia_model is not None and _sabia_tokenizer is not None:
                print("Gerando logprobs Sabiá para o texto de entrada...")
                write_logprobs(doc, sabia_file, _sabia_model, _sabia_tokenizer)


def load_best_features():
    """
    Carrega a lista de características simbólicas selecionadas a partir do arquivo salvo no treinamento.
    A ordem de prioridade é:
    1. model/features.txt (salvo por run.py ou train.py)
    2. results/best_features_four.txt (salvo por run.py --perform_feature_selection_four)
    3. results/best_features.txt (salvo por train.py --perform_feature_selection)
    4. results/best_features_three.txt
    5. Fallback com as 10 features padrão usadas por llama.py
    """
    candidate_paths = [
        "model/features.txt",
        "results/best_features_four.txt",
        "results/best_features.txt",
        "results/best_features_three.txt",
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                features = [line.strip() for line in f if line.strip()]
                if features:
                    return features

    # Fallback: mesma lista usada por llama.py durante o treinamento
    return [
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


def extract_symbolic_features(vector_map, best_features):
    """
    Calcula o vetor de características simbólicas para o documento a partir do mapeamento de distribuições dos modelos.
    """
    exp_features = []
    for exp in best_features:
        exp_tokens = get_words(exp)
        curr = vector_map[exp_tokens[0]]

        for i in range(1, len(exp_tokens)):
            if exp_tokens[i] in vec_functions:
                if i + 1 >= len(exp_tokens):
                    break
                next_vec = vector_map[exp_tokens[i + 1]]
                curr = vec_functions[exp_tokens[i]](curr, next_vec)
            elif exp_tokens[i] in scalar_functions:
                exp_features.append(scalar_functions[exp_tokens[i]](curr))
                break
    return exp_features


def predict_text(file_path, max_tokens=2047):
    """
    Lê um arquivo de texto em português, extrai as características estatísticas e simbólicas e retorna a probabilidade do texto ser gerado por IA.
    """
    # Verifica se os arquivos do modelo treinado existem
    required_model_files = ["model/model", "model/mu", "model/sigma"]
    missing = [f for f in required_model_files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(
            f"Arquivos do modelo treinado não encontrados: {missing}. "
            "Execute primeiro o treinamento com: python run.py --train_on_all_data"
        )

    best_features = load_best_features()

    model = pickle.load(open("model/model", "rb"))
    mu = pickle.load(open("model/mu", "rb"))
    sigma = pickle.load(open("model/sigma", "rb"))

    # Garante que os logprobs existam (tenta gerar com modelos locais se faltarem)
    _ensure_logprobs(file_path)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        doc = f.read().strip()
        tokens = bert_tokenizer.encode(doc)[:max_tokens]
        doc = bert_tokenizer.decode(tokens).strip()

    print(f"Entrada ({len(tokens)} tokens): {doc[:100]}...")

    if trigram_model is not None:
        trigram = np.array(score_ngram(doc, trigram_model, bert_tokenizer.encode, n=3))
        base_model = getattr(trigram_model, "base", trigram_model)
        unigram = np.array(score_ngram(doc, base_model, tokenizer.encode, n=1))
    else:
        trigram = np.zeros(len(tokens))
        unigram = np.zeros(len(tokens))

    llama3_logprobs_file = convert_file_to_logprob_file(file_path, "llama3")
    sabia_logprobs_file = convert_file_to_logprob_file(file_path, "sabia")

    if os.path.exists(llama3_logprobs_file):
        llama3 = get_logprobs(llama3_logprobs_file)[:max_tokens]
    else:
        llama3 = np.zeros(len(tokens))

    if os.path.exists(sabia_logprobs_file):
        sabia = get_logprobs(sabia_logprobs_file)[:max_tokens]
    else:
        sabia = np.zeros(len(tokens))

    t_features = t_featurize_logprobs(llama3, sabia, tokens)

    vector_map = {
        "llama3-logprobs": llama3,
        "sabia-logprobs": sabia,
        "trigram-logprobs": trigram,
        "unigram-logprobs": unigram,
    }

    exp_features = extract_symbolic_features(vector_map, best_features)

    combined_features = np.array(t_features + exp_features)

    # Proteção contra divisão por zero: sigma com zeros vira 1
    sigma_safe = np.where(sigma == 0, 1.0, sigma)
    data = (combined_features - mu) / sigma_safe

    # Verifica que o número de features corresponde ao esperado pelo modelo
    expected_n_features = model.coef_.shape[1] if hasattr(model, "coef_") else len(data)
    if data.shape[0] != expected_n_features:
        raise ValueError(
            f"Mismatch de número de features: modelo espera {expected_n_features}, "
            f"mas foram extraídas {data.shape[0]}. "
            "Verifique se as features usadas na inferência são as mesmas do treinamento."
        )

    prob_ai = model.predict_proba(data.reshape(1, -1))[:, 1][0]

    return prob_ai


def main():
    """
    Função principal que recebe o caminho do texto via linha de comando e exibe o resultado da classificação de IA.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="input.txt")
    args = parser.parse_args()

    try:
        prob_ai = predict_text(args.file)
    except FileNotFoundError as e:
        print(f"\nErro: {e}")
        sys.exit(1)
    except ValueError as e:
        print(f"\nErro: {e}")
        sys.exit(1)

    print(f"\nProbabilidade do texto ser gerado por IA: {prob_ai * 100:.2f}%")

    if prob_ai >= 0.5:
        print("Resultado: Texto gerado por INTELIGÊNCIA ARTIFICIAL.")
    else:
        print("Resultado: Texto escrito por HUMANO.")


if __name__ == "__main__":
    main()