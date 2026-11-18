import os
import numpy as np

device = "cuda"


def write_logprobs(text, file, model, tokenizer=None, max_tokens=768):
    """
    Calcula os valores -log(p) de cada token usando llama-cpp-python (GGUF)
    em uma única passagem de avaliação de prompt.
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

    lines = []
    for tid, lp in zip(target_ids, neg_log_probs):
        piece = model.detokenize([int(tid)]).decode("utf-8", errors="replace")
        # Evita espaços, tabs ou quebras de linha no token para não quebrar a leitura em colunas
        clean_piece = (
            piece.replace(" ", "▁")
            .replace("\t", "\\t")
            .replace("\n", "\\n")
            .replace("\r", "")
        )
        if not clean_piece:
            clean_piece = f"<{tid}>"
        lines.append(f"{clean_piece} {float(lp)}\n")

    with open(file, "w", encoding="utf-8") as f:
        f.writelines(lines)


write_llama_logprobs = write_logprobs