"""
Diretório: utils | Arquivo: write_logprobs.py
Propósito: Extrai log-probabilidades de textos usando o modelo local Sabiá (GGUF) via llama-cpp-python, com configuração de DLLs CUDA no Windows e escrita streaming para evitar picos de memória RAM.
"""

import os
import numpy as np


def setup_cuda_dlls():
    """
    O que faz: Registra as DLLs do CUDA 12 no PATH e no loader dinâmico do Windows para o llama-cpp-python.
    Por que faz: Garante que a biblioteca llama-cpp-python encontre as bibliotecas CUDA necessárias para execução em GPU no Windows.
    """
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
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
            if d not in current_path:
                current_path = d + os.pathsep + current_path
        os.environ["PATH"] = current_path


def load_llama_model(sabia_dir=None, n_ctx=768, n_batch=512):
    """
    O que faz: Carrega o modelo Sabiá em formato GGUF via llama-cpp-python com os hiperparâmetros exigidos (n_ctx=768, n_batch=512).
    Por que faz: Fornece uma única porta de entrada para inicialização do LLM local, evitando carregamentos duplicados do modelo.
    """
    setup_cuda_dlls()
    from llama_cpp import Llama

    if sabia_dir is None:
        sabia_dir = os.path.join(os.getcwd(), "Sabia", ".cache", "huggingface", "download")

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
        n_ctx=n_ctx,
        n_batch=n_batch,
        n_gpu_layers=gpu_layers,
        logits_all=True,
        verbose=False,
    )
    return llm


def sanitize_token(piece: str, token_id: int = 0) -> str:
    """
    O que faz: Sanitiza um token decodificado substituindo espaços e caracteres de quebra por placeholders seguros.
    Por que faz: Mantém a integridade do formato de arquivo de log-probabilidade ('<token> <logprob>') ao evitar caracteres que quebram a leitura em colunas.
    """
    clean_piece = (
        piece.replace(" ", "▁")
        .replace("\t", "\\t")
        .replace("\n", "\\n")
        .replace("\r", "")
    )
    return clean_piece if clean_piece else f"<{token_id}>"


def write_logprobs(text, file, model, tokenizer=None, max_tokens=768):
    """
    O que faz: Calcula os valores -log(p) de cada token do texto usando o modelo GGUF e grava o resultado em arquivo linha por linha.
    Por que faz: Extrai os log-probabilidades necessários para o classificador, usando gerador para evitar consumo excessivo de RAM e liberando matrizes grandes imediatamente.
    """
    ctx_limit = min(max_tokens, model.n_ctx()) if hasattr(model, "n_ctx") else max_tokens
    tokens = model.tokenize(text.encode("utf-8"), add_bos=True)[:ctx_limit]

    out_dir = os.path.dirname(file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if len(tokens) < 2:
        with open(file, "w", encoding="utf-8") as f:
            f.write("")
        return

    model.reset()
    model.eval(tokens)

    # Logits de cada posição i preveem o token i + 1
    logits = np.asarray(model.scores[: len(tokens) - 1], dtype=np.float32)
    target_ids = np.array(tokens[1:], dtype=np.int64)

    # Log-softmax numericamente estável em NumPy puro
    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    neg_log_probs = -log_probs[np.arange(len(target_ids)), target_ids]

    # Otimização de memória: libera imediatamente matrizes grandes (centenas de MB)
    del logits, max_logits, shifted, log_probs

    # Otimização com gerador: grava linha por linha sem criar lista gigante em RAM
    def _line_generator():
        for tid, lp in zip(target_ids, neg_log_probs):
            piece = model.detokenize([int(tid)]).decode("utf-8", errors="replace")
            clean_piece = sanitize_token(piece, tid)
            yield f"{clean_piece} {float(lp)}\n"

    with open(file, "w", encoding="utf-8") as f:
        f.writelines(_line_generator())
