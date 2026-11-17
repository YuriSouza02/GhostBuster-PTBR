"""
Modificações:
1. Remoção das bibliotecas 'openai' e 'tiktoken'.
2. Exclusão da função antiga de extração via API do GPT-3/Davinci.
3. Criação de uma função genérica (write_logprobs) que recebe dinamicamente o modelo e o tokenizador (LLaMA-3 ou Sabiá).
4. Substituição do mapeamento manual de vocabulário pelo uso nativo de 'convert_ids_to_tokens'.
5. Proteção matemática contra log(0) e adição de 'encoding="utf-8"' no salvamento do arquivo.
6. CORREÇÃO CRÍTICA: O tokenizador passado DEVE ser o tokenizador nativo do modelo Causal LM
   (LLaMA-3 ou Sabiá), NÃO o BERTimbau. Usar tokenizadores incompatíveis produz tokens sem
   sentido e logprobs inválidos.
"""

import numpy as np
import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_logprobs(text, file, model, tokenizer=None):
    """
    Processa o texto em um modelo Causal LM local (como LLaMA-3 ou Sabiá),
    extrai as probabilidades (logprobs) de cada token gerado e salva em arquivo.

    O parâmetro 'tokenizer' DEVE ser o tokenizador nativo do modelo Causal LM
    sendo usado (ex: AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")).
    Não use o tokenizador do BERTimbau aqui, pois os subwords são incompatíveis.
    """
    if tokenizer is None:
        raise ValueError(
            "tokenizer é obrigatório. Passe o tokenizador nativo do modelo Causal LM "
            "(ex: AutoTokenizer.from_pretrained('meta-llama/Meta-Llama-3-8B')). "
            "Não use o tokenizador do BERTimbau."
        )

    # Validação runtime: detecta se o tokenizer parece ser do BERTimbau
    # (usa subwords com prefixo '##', típico do WordPiece do BERT)
    try:
        test_tokens = tokenizer.convert_ids_to_tokens([0, 1, 2, 3])
        if any("##" in str(t) for t in test_tokens):
            raise ValueError(
                "O tokenizador parece ser do BERTimbau (detectados subwords com '##'). "
                "write_logprobs requer o tokenizador nativo do modelo Causal LM "
                "(LLaMA-3, Sabiá, etc.). Usar BERTimbau produzirá logprobs inválidos."
            )
    except Exception:
        # Se o tokenizer não suportar convert_ids_to_tokens, ignora a validação
        pass

    with torch.no_grad():
        encodings = tokenizer(text, return_tensors="pt").to(device)
        input_ids = encodings["input_ids"]

        outputs = model(input_ids)
        logits = F.softmax(outputs.logits, dim=2)

        indices = input_ids[:, 1:].unsqueeze(2)

        subwords = tokenizer.convert_ids_to_tokens(input_ids[0][1:])

        subprobs = (
            torch.gather(logits[:, :-1, :], dim=2, index=indices)
            .flatten()
            .cpu()
            .float()
            .detach()
            .numpy()
        )

    to_write = ""
    for w, p in zip(subwords, subprobs):
        log_p = -np.log(p) if p > 0 else float('inf')
        to_write += f"{w} {log_p}\n"

    with open(file, "w", encoding="utf-8") as f:
        f.write(to_write)


write_llama_logprobs = write_logprobs
