"""
Diretório: raiz | Arquivo: classify.py
Propósito: Classifica textos em português como gerados por IA ou humanos, extraindo características via modelo local Sabiá (GGUF), n-gramas e regressão logística calibrada.
"""

import argparse
import gc
import os
import sys
import joblib
import numpy as np

from utils.featurize import (
    convert_file_to_logprob_file,
    get_logprobs_and_tokens,
    save_logprob_freshness,
    score_ngram,
    t_featurize_logprobs,
    verify_logprob_freshness,
)
from utils.load import (
    get_bert_tokenizer,
    load_best_features,
    load_trigram_model,
    read_text_file,
)
from utils.symbolic import calc_symbolic_feature
from utils.write_logprobs import load_llama_model, write_logprobs

_sabia_model = None


def _release_local_model():
    """
    O que faz: Libera o modelo Sabiá GGUF da memória VRAM e RAM após a extração dos logprobs.
    Por que faz: Evita manter o modelo LLM carregado desnecessariamente, liberando memória para outras operações.
    """
    global _sabia_model
    if _sabia_model is not None:
        del _sabia_model
        _sabia_model = None
    gc.collect()


def _ensure_logprobs(file_path, doc=None, allow_local_llm=False, max_tokens=768):
    """
    O que faz: Garante que o arquivo de logprobs do Sabiá exista e esteja atualizado com o texto atual.
    Por que faz: Evita re-leitura do arquivo do disco quando o texto já foi carregado, e gera logprobs localmente apenas quando necessário.
    """
    global _sabia_model

    if doc is None:
        doc = read_text_file(file_path)

    sabia_file = convert_file_to_logprob_file(file_path, "sabia")

    if os.path.exists(sabia_file) and verify_logprob_freshness(sabia_file, doc, "sabia"):
        return

    if not allow_local_llm:
        print(f"\nAVISO: Arquivo de logprobs ausente ou desatualizado: {sabia_file}")
        print("Para gerá-lo localmente, será necessário carregar o modelo Sabiá (7B) local.")
        confirm = input("Deseja prosseguir com a geração local? (s/N): ").strip().lower()
        if confirm not in ("s", "sim", "y", "yes"):
            print("Execução cancelada pelo usuário.")
            sys.exit(1)

    os.makedirs(os.path.dirname(sabia_file), exist_ok=True)

    if _sabia_model is None:
        _sabia_model = load_llama_model()

    if _sabia_model is not None:
        print("Gerando logprobs Sabiá para o texto de entrada...")
        write_logprobs(doc, sabia_file, _sabia_model, max_tokens=max_tokens)
        save_logprob_freshness(sabia_file, doc, "sabia")
        _release_local_model()


def extract_symbolic_features(vector_map, best_features):
    """
    O que faz: Calcula o vetor de características simbólicas para o documento a partir do mapeamento de logprobs.
    Por que faz: Utiliza a função unificada calc_symbolic_feature para evitar duplicação de lógica de avaliação simbólica.
    """
    return [calc_symbolic_feature(None, exp, vector_map) for exp in best_features]


def predict_text(file_path, max_tokens=768, allow_local_llm=False):
    """
    O que faz: Lê um arquivo de texto, extrai características via Sabiá e retorna a probabilidade de o texto ser gerado por IA.
    Por que faz: Fornece a interface principal de inferência do classificador, aplicando pipeline otimizado em memória e tempo de execução.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {file_path}")

    required_model_files = ["model/model", "model/mu", "model/sigma"]
    missing = [f for f in required_model_files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(
            f"Arquivos do modelo treinado não encontrados: {missing}. "
            "Execute primeiro o treinamento com: python train.py --perform_feature_selection"
        )

    raw_doc = read_text_file(file_path)

    best_features = load_best_features()

    model = joblib.load("model/model")
    mu = joblib.load("model/mu")
    sigma = joblib.load("model/sigma")

    _ensure_logprobs(file_path, doc=raw_doc, allow_local_llm=allow_local_llm, max_tokens=max_tokens)

    bert_tokenizer = get_bert_tokenizer()
    token_ids = bert_tokenizer.encode(raw_doc, add_special_tokens=False)[:max_tokens]
    doc_preview = bert_tokenizer.decode(token_ids).strip()

    print(f"Entrada ({len(token_ids)} tokens): {doc_preview[:100]}...")

    trigram_model = load_trigram_model()
    if trigram_model is not None:
        trigram = score_ngram(token_ids, trigram_model, n=3)
        base_model = getattr(trigram_model, "base", trigram_model)
        unigram = score_ngram(token_ids, base_model, n=1)
    else:
        trigram = np.zeros(len(token_ids))
        unigram = np.zeros(len(token_ids))

    sabia_logprobs_file = convert_file_to_logprob_file(file_path, "sabia")

    if os.path.exists(sabia_logprobs_file):
        sabia, tokens = get_logprobs_and_tokens(sabia_logprobs_file, max_tokens=max_tokens)
    else:
        sabia = np.zeros(len(token_ids))
        tokens = bert_tokenizer.convert_ids_to_tokens(token_ids)

    llama_dummy = np.array([], dtype=np.float64)
    t_features = t_featurize_logprobs(llama_dummy, sabia, tokens)

    vector_map = {
        "sabia-logprobs": sabia,
        "trigram-logprobs": trigram,
        "unigram-logprobs": unigram,
        "llama3-logprobs": llama_dummy,
    }

    exp_features = extract_symbolic_features(vector_map, best_features)
    combined_features = np.array(t_features + exp_features)

    sigma_safe = np.where(sigma == 0, 1.0, sigma)
    data = (combined_features - mu) / sigma_safe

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
    O que faz: Recebe o caminho do texto via linha de comando e exibe o resultado da classificação de IA.
    Por que faz: Fornece o ponto de entrada de linha de comando para o classificador de autoria.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="input.txt")
    parser.add_argument(
        "--allow_local_llm",
        action="store_true",
        help="Permite carregar o Sabiá localmente caso os arquivos de logprobs não existam.",
    )
    args = parser.parse_args()

    try:
        prob_ai = predict_text(args.file, allow_local_llm=args.allow_local_llm)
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
