"""
Diretório: utils | Arquivo: write_logprobs.py
Propósito: Extrai log-probabilidades de textos usando o modelo local Sabiá (GGUF) via llama-cpp-python, com configuração de DLLs CUDA no Windows e escrita streaming para evitar picos de memória RAM.
"""

import os
import re

import numpy as np


_cuda_dlls_configured = False
_dll_dir_handles = []


def setup_cuda_dlls():
    """
    O que faz: Registra as DLLs do CUDA 12 no PATH e no loader dinâmico do Windows para o llama-cpp-python.
    Por que faz: Garante que a biblioteca llama-cpp-python encontre as bibliotecas CUDA necessárias para execução em GPU no Windows.
    """
    global _cuda_dlls_configured
    if _cuda_dlls_configured or os.name != "nt":
        return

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
    path_entries = [p for p in current_path.split(os.pathsep) if p]
    path_set = set(path_entries)

    for d in dll_dirs:
        if hasattr(os, "add_dll_directory"):
            try:
                _dll_dir_handles.append(os.add_dll_directory(d))
            except OSError:
                pass
        if d not in path_set:
            path_entries.insert(0, d)
            path_set.add(d)

    os.environ["PATH"] = os.pathsep.join(path_entries)
    _cuda_dlls_configured = True


def load_llama_model(sabia_dir=None, n_ctx=768, n_batch=512, n_gpu_layers=None):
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
        gpu_layers = 24 if n_gpu_layers is None else n_gpu_layers
    elif os.path.exists(q3_path):
        gguf_path = q3_path
        gpu_layers = -1 if n_gpu_layers is None else n_gpu_layers
    else:
        raise FileNotFoundError(
            f"Nenhum arquivo .gguf (Q4_K_M ou Q3_K_M) encontrado em: {sabia_dir}"
        )

    effective_ctx = min(n_ctx, 768)
    effective_batch = min(n_batch, effective_ctx)

    return Llama(
        model_path=gguf_path,
        n_ctx=effective_ctx,
        n_batch=effective_batch,
        n_gpu_layers=gpu_layers,
        logits_all=True,
        verbose=False,
    )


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
    clean_piece = re.sub(r"\s+", "▁", clean_piece)
    return clean_piece if clean_piece else f"<{token_id}>"


def extract_logprobs(text, model, max_tokens=768):
    """Calcula -log(p) e tokens sanitizados em memória sem gravar em disco."""
    if not text:
        return np.array([], dtype=np.float64), []

    model_ctx = model.n_ctx() if hasattr(model, "n_ctx") else 768
    ctx_limit = min(max_tokens, model_ctx) if max_tokens is not None else model_ctx
    tokens = model.tokenize(text.encode("utf-8"), add_bos=True)[:ctx_limit]

    if len(tokens) < 2:
        return np.array([], dtype=np.float64), []

    model.reset()
    model.eval(tokens)

    if getattr(model, "scores", None) is None:
        raise ValueError(
            "model.scores está indisponível. Inicialize o modelo Llama com logits_all=True."
        )

    logits = np.asarray(model.scores[: len(tokens) - 1], dtype=np.float32)
    target_ids = np.array(tokens[1:], dtype=np.int64)

    max_logits = np.max(logits, axis=1, keepdims=True)
    shifted = logits - max_logits
    target_shifted = shifted[np.arange(len(target_ids)), target_ids].copy()
    np.exp(shifted, out=shifted)
    log_sum_exp = np.log(np.sum(shifted, axis=1))
    neg_log_probs = (log_sum_exp - target_shifted).astype(np.float64)

    del logits, max_logits, shifted, target_shifted, log_sum_exp

    clean_tokens = []
    for tid in target_ids:
        raw = model.detokenize([int(tid)])
        piece = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        clean_tokens.append(sanitize_token(piece, int(tid)))

    return neg_log_probs, clean_tokens


def write_logprobs(text, file, model, tokenizer=None, max_tokens=768):
    """Calcula os valores -log(p) de cada token e grava em arquivo."""
    out_dir = os.path.dirname(file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    neg_log_probs, clean_tokens = extract_logprobs(text, model, max_tokens=max_tokens)

    with open(file, "w", encoding="utf-8") as f:
        for clean_piece, lp in zip(clean_tokens, neg_log_probs):
            f.write(f"{clean_piece} {float(lp)}\n")