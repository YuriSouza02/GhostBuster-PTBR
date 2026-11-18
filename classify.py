"""
Modificações:
1. Remoção da API da OpenAI para rodar inferência puramente local.
2. Tokenizador para Português BERTimbau (apenas para score_ngram / trigramas).
3. Adaptação para uso EXCLUSIVO do modelo Sabiá (LLaMA-3 removido para maior leveza).
4. Substituição do treinamento dinâmico pelo carregamento do arquivo estático.
5. Unificação da lista de features com o treinamento (model/features.txt), com fallback para results/best_features_four.txt.
6. Carregamento opcional do modelo local (Sabiá GGUF via llama-cpp-python) apenas via flag --allow_local_llm.
7. Proteção contra divisão por zero na normalização (sigma_safe).
8. Verificação de existência dos arquivos do modelo treinado.
9. Validação de compatibilidade de número de features entre inferência e modelo treinado.
10. Uso de data.reshape(1, -1) padrão sklearn em vez de reshape(-1, 1).T.
11. Otimização de VRAM e tempo: inferência via GGUF (llama-cpp-python), carregamento offline
    prioritário do BERTimbau, regeneração automática de cache desatualizado e liberação imediata da GPU.
"""

import argparse
import gc
import os
import sys
import joblib
import numpy as np
from transformers import AutoTokenizer

from utils.featurize import (
    convert_file_to_logprob_file,
    get_logprobs,
    get_tokens,
    save_logprob_freshness,
    score_ngram,
    t_featurize_logprobs,
    verify_logprob_freshness,
)
from utils.symbolic import get_words, scalar_functions, vec_functions
from utils.write_logprobs import write_logprobs

_bert_tokenizer = None
_trigram_model = None
_sabia_model = None
_sabia_tokenizer = None


def _get_bert_tokenizer():
    """
    Carrega o tokenizador BERTimbau de forma preguiçosa (lazy loading) apenas na
    primeira utilização, evitando download desnecessário na importação do módulo.
    """
    global _bert_tokenizer
    if _bert_tokenizer is None:
        try:
            _bert_tokenizer = AutoTokenizer.from_pretrained(
                "neuralmind/bert-base-portuguese-cased",
                local_files_only=True,
            )
        except OSError:
            _bert_tokenizer = AutoTokenizer.from_pretrained(
                "neuralmind/bert-base-portuguese-cased"
            )
    return _bert_tokenizer


def _get_trigram_model():
    """
    Carrega o modelo de trigramas sob demanda apenas quando a inferência é iniciada.
    """
    global _trigram_model
    if _trigram_model is None and os.path.exists("model/trigram_model_pt.pkl"):
        _trigram_model = joblib.load("model/trigram_model_pt.pkl")
    return _trigram_model


def _load_local_model_and_tokenizer(model_name=None, use_4bit=True):
    """
    Carrega o Sabiá-7B em formato GGUF via llama-cpp-python,
    registrando as DLLs do CUDA 12 no PATH e no loader do Windows.
    """
    try:
        if os.name == "nt":
            import glob
            import site
            import sysconfig

            search_roots = set(site.getsitepackages())
            for key in ("purelib", "platlib"):
                p = sysconfig.get_path(key)
                if p:
                    search_roots.add(p)

            dll_dirs = []
            for root in search_roots:
                llama_lib = os.path.join(root, "llama_cpp", "lib")
                if os.path.isdir(llama_lib):
                    dll_dirs.append(llama_lib)
                for nv_bin in glob.glob(os.path.join(root, "nvidia", "*", "bin")):
                    if os.path.isdir(nv_bin):
                        dll_dirs.append(nv_bin)

            current_path = os.environ.get("PATH", "")
            for d in dll_dirs:
                os.add_dll_directory(d)
                if d not in current_path:
                    current_path = d + os.pathsep + current_path
            os.environ["PATH"] = current_path

        from llama_cpp import Llama

        sabia_dir = os.path.join(os.getcwd(), "Sabia")
        q4_path = os.path.join(sabia_dir, "sabia-7b.Q4_K_M.gguf")
        q3_path = os.path.join(sabia_dir, "sabia-7b.Q3_K_M.gguf")

        if os.path.exists(q4_path):
            gguf_path = q4_path
            gpu_layers = 24
        elif os.path.exists(q3_path):
            gguf_path = q3_path
            gpu_layers = -1
        else:
            raise FileNotFoundError(
                f"Nenhum arquivo .gguf (Q4_K_M ou Q3_K_M) encontrado em: {sabia_dir}"
            )

        llm = Llama(
            model_path=gguf_path,
            n_ctx=768,
            n_batch=512,
            n_gpu_layers=gpu_layers,
            logits_all=True,
            verbose=False,
        )
        return llm, llm
    except Exception as e:
        print(f"Aviso: não foi possível carregar o modelo GGUF: {e}")
        return None, None

def _release_local_model():
    """
    Libera o Sabiá GGUF da memória VRAM e RAM após a extração dos logprobs.
    """
    global _sabia_model, _sabia_tokenizer
    _sabia_model = None
    _sabia_tokenizer = None
    gc.collect()


def _ensure_logprobs(file_path, allow_local_llm=False, max_tokens=768):
    """
    Garante que o arquivo de logprobs do Sabiá exista e esteja atualizado com o texto atual.
    Se faltar ou estiver desatualizado e allow_local_llm=True, gera localmente.
    """
    global _sabia_model, _sabia_tokenizer

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        doc = f.read().strip()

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
        _sabia_model, _sabia_tokenizer = _load_local_model_and_tokenizer(
            "maritaca-ai/sabia-7b"
        )

    if _sabia_model is not None and _sabia_tokenizer is not None:
        print("Gerando logprobs Sabiá para o texto de entrada...")
        try:
            write_logprobs(
                doc, sabia_file, _sabia_model, _sabia_tokenizer, max_tokens=max_tokens
            )
        except TypeError:
            write_logprobs(doc, sabia_file, _sabia_model, _sabia_tokenizer)
        save_logprob_freshness(sabia_file, doc, "sabia")
        _release_local_model()


def load_best_features():
    """
    Carrega a lista de características simbólicas selecionadas a partir do arquivo salvo no treinamento.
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

    return [
        "sabia-logprobs v-div unigram-logprobs v-> trigram-logprobs s-avg",
        "trigram-logprobs v-sub sabia-logprobs s-avg",
        "trigram-logprobs v-div sabia-logprobs s-avg-top-25",
        "sabia-logprobs v-div unigram-logprobs v-< trigram-logprobs s-avg",
    ]


def extract_symbolic_features(vector_map, best_features):
    """
    Calcula o vetor de características simbólicas para o documento a partir do mapeamento.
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


def predict_text(file_path, max_tokens=768, allow_local_llm=False):
    """
    Lê um arquivo de texto, extrai características via Sabiá e retorna probabilidade.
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

    best_features = load_best_features()

    model = joblib.load("model/model")
    mu = joblib.load("model/mu")
    sigma = joblib.load("model/sigma")

    _ensure_logprobs(file_path, allow_local_llm=allow_local_llm, max_tokens=max_tokens)

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_doc = f.read().strip()

    bert_tokenizer = _get_bert_tokenizer()
    encode_fn = lambda text: bert_tokenizer.encode(text, add_special_tokens=False)
    token_ids = encode_fn(raw_doc)[:max_tokens]
    doc = bert_tokenizer.decode(token_ids).strip()

    print(f"Entrada ({len(token_ids)} tokens): {doc[:100]}...")

    trigram_model = _get_trigram_model()
    if trigram_model is not None:
        trigram = np.array(score_ngram(raw_doc, trigram_model, encode_fn, n=3))[:max_tokens]
        base_model = getattr(trigram_model, "base", trigram_model)
        unigram = np.array(score_ngram(raw_doc, base_model, encode_fn, n=1))[:max_tokens]
    else:
        trigram = np.zeros(len(token_ids))
        unigram = np.zeros(len(token_ids))

    sabia_logprobs_file = convert_file_to_logprob_file(file_path, "sabia")

    if os.path.exists(sabia_logprobs_file):
        sabia = get_logprobs(sabia_logprobs_file)[:max_tokens]
        tokens = get_tokens(sabia_logprobs_file)[:max_tokens]
    else:
        sabia = np.zeros(len(token_ids))
        tokens = bert_tokenizer.convert_ids_to_tokens(token_ids)

    llama_dummy = np.zeros(len(token_ids))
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
    Função principal que recebe o caminho do texto via linha de comando e exibe o resultado da classificação de IA.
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