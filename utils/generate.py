"""
Modificações:
1. Remoção da extração de logprobs usando a API legada da OpenAI ('davinci' e 'ada'). A extração agora ocorre nos scripts principais (usando LLaMA-3 e Sabiá locais).
2. Adição de 'encoding="utf-8"' nas operações de salvamento de arquivos para preservar a acentuação do português.
3. Adição de verificação segura para a criação do diretório de saída (os.makedirs).
4. Tratamento básico de exceções (try/except) para não quebrar o loop completo em caso de falha persistente da API.
"""

import math
import os
import tqdm
import openai

from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def openai_backoff(**kwargs):
    """
    Realiza chamadas para a API da OpenAI com política de repetição (backoff exponencial)
    em caso de falhas temporárias (ex: RateLimitError).
    """
    return openai.ChatCompletion.create(**kwargs)


def generate_documents(output_dir, prompts, verbose=True, force_regenerate=False):
    """
    Gera documentos sintéticos utilizando a API da OpenAI a partir de uma lista de prompts.
    Nota: A extração de logprobs foi removida deste utilitário, pois agora é gerenciada por
    modelos locais (LLaMA-3/Sabiá) no arquivo principal de geração de dados.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print("Gerando artigos sintéticos...")

    for idx, prompt in (
        enumerate(tqdm.tqdm(prompts)) if verbose else enumerate(prompts)
    ):
        file_path = f"{output_dir}/{idx}.txt"

        if os.path.exists(file_path) and not force_regenerate:
            continue

        try:
            response = openai_backoff(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )
            reply = response["choices"][0]["message"]["content"].strip()

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(f"{reply}")
        except Exception as e:
            if verbose:
                print(f"Erro ao gerar documento {idx}: {e}")
