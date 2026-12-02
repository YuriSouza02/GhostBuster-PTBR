"""
Diretório: raiz | Arquivo: classify.py
Propósito: Classifica textos em português como gerados por IA ou humanos, extraindo características via modelo local Sabiá (GGUF), n-gramas e regressão logística calibrada.
"""

import argparse
import gc
import os
import re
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
from utils.write_logprobs import extract_logprobs, load_llama_model, write_logprobs

_sabia_model = None


def _release_local_model():
    """Libera o modelo Sabiá GGUF da memória VRAM e RAM após a extração dos logprobs."""
    global _sabia_model
    if _sabia_model is not None:
        del _sabia_model
        _sabia_model = None
    gc.collect()


def _ensure_logprobs(
    file_path,
    doc=None,
    allow_local_llm=False,
    max_tokens=768,
    gpu_layers=None,
    force_recompute=False,
):
    """Garante que o arquivo de logprobs do Sabiá exista e esteja atualizado para o texto e limite de tokens."""
    global _sabia_model

    if doc is None:
        doc = read_text_file(file_path)

    sabia_file = convert_file_to_logprob_file(file_path, "sabia")

    if (
        not force_recompute
        and os.path.exists(sabia_file)
        and verify_logprob_freshness(sabia_file, doc, "sabia", max_tokens=max_tokens)
    ):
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
        _sabia_model = load_llama_model(n_ctx=max_tokens, n_gpu_layers=gpu_layers)

    if _sabia_model is not None:
        print(f"Gerando logprobs Sabiá para o texto de entrada (até {max_tokens} tokens)...")
        write_logprobs(doc, sabia_file, _sabia_model, max_tokens=max_tokens)
        save_logprob_freshness(sabia_file, doc, "sabia", max_tokens=max_tokens)
        _release_local_model()


def extract_symbolic_features(vector_map, best_features):
    """Calcula o vetor de características simbólicas a partir do mapeamento de logprobs."""
    return [calc_symbolic_feature(None, exp, vector_map) for exp in best_features]


def _split_text_chunks(text, tokenizer, max_tokens):
    """Divide o texto em blocos que cabem em max_tokens preservando quebras de linha e pontuação."""
    pieces = re.findall(r"\S+\s*", text)
    if not pieces:
        return [text]

    chunks = []
    current_pieces = []
    step = 30

    for i in range(0, len(pieces), step):
        batch = pieces[i : i + step]
        candidate = "".join(current_pieces + batch)
        if current_pieces and len(tokenizer.encode(candidate, add_special_tokens=False)) > max_tokens:
            chunks.append("".join(current_pieces).strip())
            current_pieces = batch
        else:
            current_pieces.extend(batch)

    if current_pieces:
        chunks.append("".join(current_pieces).strip())

    return [c for c in chunks if c]


def _score_single_window(
    text,
    sabia,
    tokens,
    bert_tokenizer,
    trigram_model,
    best_features,
    model,
    mu,
    sigma,
    max_tokens,
):
    """Calcula a probabilidade de IA para uma janela de texto."""
    token_ids = bert_tokenizer.encode(text, add_special_tokens=False)[:max_tokens]

    if trigram_model is not None:
        trigram = score_ngram(token_ids, trigram_model, n=3)
        base_model = getattr(trigram_model, "base", trigram_model)
        unigram = score_ngram(token_ids, base_model, n=1)
    else:
        trigram = np.zeros(len(token_ids), dtype=np.float64)
        unigram = np.zeros(len(token_ids), dtype=np.float64)

    llama_dummy = np.array([], dtype=np.float64)
    t_features = t_featurize_logprobs(llama_dummy, sabia, tokens)

    vector_map = {
        "sabia-logprobs": sabia,
        "trigram-logprobs": trigram,
        "unigram-logprobs": unigram,
        "llama3-logprobs": llama_dummy,
    }

    exp_features = extract_symbolic_features(vector_map, best_features)
    combined_features = np.array(t_features + exp_features, dtype=np.float64)

    sigma_safe = np.where(sigma == 0, 1.0, sigma)
    data = (combined_features - mu) / sigma_safe

    expected_n_features = model.coef_.shape[1] if hasattr(model, "coef_") else len(data)
    if data.shape[0] != expected_n_features:
        raise ValueError(
            f"Mismatch de número de features: modelo espera {expected_n_features}, "
            f"mas foram extraídas {data.shape[0]}. "
            "Verifique se as features usadas na inferência são as mesmas do treinamento."
        )

    prob_ai = float(model.predict_proba(data.reshape(1, -1))[:, 1][0])
    return prob_ai, len(sabia)


def predict_text(
    file_path,
    max_tokens=768,
    allow_local_llm=False,
    gpu_layers=None,
    full_doc=False,
    force_recompute=False,
):
    """Lê um arquivo de texto, extrai características via Sabiá e retorna a probabilidade de ser gerado por IA."""
    global _sabia_model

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

    bert_tokenizer = get_bert_tokenizer()
    trigram_model = load_trigram_model()
    if trigram_model is None:
        print("AVISO: model/trigram_model_pt.pkl não encontrado. Features de n-grama serão zeradas.")

    total_bert_tokens = len(bert_tokenizer.encode(raw_doc, add_special_tokens=False))

    if full_doc and total_bert_tokens > max_tokens:
        chunks = _split_text_chunks(raw_doc, bert_tokenizer, max_tokens)
        print(
            f"Documento longo ({total_bert_tokens} tokens BERT). "
            f"Avaliando {len(chunks)} blocos de até {max_tokens} tokens..."
        )

        if not allow_local_llm:
            confirm = input("O modo --full_doc requer o Sabiá local. Continuar? (s/N): ").strip().lower()
            if confirm not in ("s", "sim", "y", "yes"):
                print("Execução cancelada pelo usuário.")
                sys.exit(1)

        if _sabia_model is None:
            _sabia_model = load_llama_model(n_ctx=max_tokens, n_gpu_layers=gpu_layers)

        probs, weights = [], []
        try:
            for idx, chunk in enumerate(chunks, 1):
                sabia, tokens = extract_logprobs(chunk, _sabia_model, max_tokens=max_tokens)
                p, w = _score_single_window(
                    chunk,
                    sabia,
                    tokens,
                    bert_tokenizer,
                    trigram_model,
                    best_features,
                    model,
                    mu,
                    sigma,
                    max_tokens,
                )
                print(f"  Bloco {idx}/{len(chunks)} ({w} tokens Sabiá): {p * 100:.2f}% IA")
                probs.append(p)
                weights.append(max(w, 1))
        finally:
            _release_local_model()

        return float(np.average(probs, weights=weights))

    _ensure_logprobs(
        file_path,
        doc=raw_doc,
        allow_local_llm=allow_local_llm,
        max_tokens=max_tokens,
        gpu_layers=gpu_layers,
        force_recompute=force_recompute,
    )

    token_ids = bert_tokenizer.encode(raw_doc, add_special_tokens=False)[:max_tokens]
    doc_preview = bert_tokenizer.decode(token_ids).strip()
    print(f"Entrada ({len(token_ids)}/{total_bert_tokens} tokens): {doc_preview[:100]}...")

    sabia_logprobs_file = convert_file_to_logprob_file(file_path, "sabia")
    if os.path.exists(sabia_logprobs_file):
        sabia, tokens = get_logprobs_and_tokens(sabia_logprobs_file, max_tokens=max_tokens)
    else:
        sabia = np.zeros(len(token_ids), dtype=np.float64)
        tokens = bert_tokenizer.convert_ids_to_tokens(token_ids)

    prob_ai, _ = _score_single_window(
        raw_doc,
        sabia,
        tokens,
        bert_tokenizer,
        trigram_model,
        best_features,
        model,
        mu,
        sigma,
        max_tokens,
    )
    return prob_ai


def main():
    """Recebe o caminho do texto via linha de comando e exibe o resultado da classificação."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="input.txt")
    parser.add_argument(
        "--allow_local_llm",
        action="store_true",
        help="Permite carregar o Sabiá localmente caso os arquivos de logprobs não existam.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=768,
        help="Janela máxima de tokens por avaliação (máximo nativo do Sabiá: 768).",
    )
    parser.add_argument(
        "--gpu_layers",
        type=int,
        default=None,
        help="Número de camadas na GPU (reduza para 18-20 se faltar VRAM em 768 tokens).",
    )
    parser.add_argument(
        "--full_doc",
        action="store_true",
        help="Avalia o documento inteiro em múltiplos blocos quando exceder --max_tokens.",
    )
    parser.add_argument(
        "--force_recompute",
        action="store_true",
        help="Ignora o cache de logprobs em disco e recalcula com o Sabiá.",
    )
    args = parser.parse_args()

    try:
        prob_ai = predict_text(
            args.file,
            max_tokens=args.max_tokens,
            allow_local_llm=args.allow_local_llm,
            gpu_layers=args.gpu_layers,
            full_doc=args.full_doc,
            force_recompute=args.force_recompute,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"\nErro: {e}")
        sys.exit(1)

    print(f"\nProbabilidade do texto ser gerado por IA: {prob_ai * 100:.2f}%")

    if prob_ai >= 0.5:
        print("Resultado: Texto gerado por INTELIGÊNCIA ARTIFICIAL.")
    else:
        print("Resultado: Texto escrito por HUMANO.")


if __name__ == "__main__":
    main()