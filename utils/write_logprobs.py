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

# Define o dispositivo global (Placa de vídeo se disponível, senão CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def write_logprobs(text, file, model, tokenizer=None):
    """
    Processa o texto em um modelo Causal LM local (como LLaMA-3 ou Sabiá),
    extrai as probabilidades (logprobs) de cada token gerado e salva em arquivo.

    ATENÇÃO: O parâmetro 'tokenizer' DEVE ser o tokenizador nativo do modelo Causal LM
    sendo usado (ex: AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")).
    NÃO use o tokenizador do BERTimbau aqui, pois os subwords são incompatíveis.
    """
    if tokenizer is None:
        raise ValueError(
            "tokenizer é obrigatório. Passe o tokenizador nativo do modelo Causal LM "
            "(ex: AutoTokenizer.from_pretrained('meta-llama/Meta-Llama-3-8B')). "
            "Não use o tokenizador do BERTimbau."
        )

    with torch.no_grad():
        # Tokeniza o texto e envia para a GPU/CPU
        encodings = tokenizer(text, return_tensors="pt").to(device)
        input_ids = encodings["input_ids"]

        # Passa os tokens pelo modelo para obter os logits brutos
        outputs = model(input_ids)
        logits = F.softmax(outputs.logits, dim=2)

        # Desloca os índices em 1 para obter a probabilidade do "próximo token"
        indices = input_ids[:, 1:].unsqueeze(2)

        # Converte os IDs de volta para o texto (subpalavras/tokens)
        subwords = tokenizer.convert_ids_to_tokens(input_ids[0][1:])

        # Extrai a probabilidade exata dos tokens que realmente compõem o texto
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
        # Proteção matemática: caso o modelo retorne probabilidade 0, evitamos log(0)
        log_p = -np.log(p) if p > 0 else float('inf')
        to_write += f"{w} {log_p}\n"

    # Salva o arquivo em disco usando UTF-8 para preservar a acentuação brasileira
    with open(file, "w", encoding="utf-8") as f:
        f.write(to_write)


# Alias para retrocompatibilidade
write_llama_logprobs = write_logprobs
