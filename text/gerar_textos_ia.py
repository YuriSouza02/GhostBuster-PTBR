"""
Diretório: text | Arquivo: gerar_textos_ia.py
Propósito: Gera textos em português usando IA (API da Groq) a partir de prompts previamente criados, salvando os resultados na pasta data/IA para uso no classificador.
"""

import os
import time
from groq import Groq

CHAVE_API_GROQ = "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"
MODELO = "openai/gpt-oss-120b"

client = Groq(api_key=CHAVE_API_GROQ)

pasta_human = "data/human"
pasta_prompts = "data/prompts"
pasta_ia = "data/IA"

os.makedirs(pasta_ia, exist_ok=True)


def round_to_100(n):
    """
    O que faz: Arredonda um número para a centena mais próxima, com mínimo de 100.
    Por que faz: Define o tamanho alvo dos textos gerados pela IA seguindo a convenção do Table 8 do Ghostbuster.
    """
    return max(100, int(round(n / 100.0)) * 100)


print(f"--- ETAPA 2 (GHOSTBUSTER): GERANDO TEXTOS DE IA COM {MODELO} ---\n")

for i in range(1, 101):
  caminho_prompt = os.path.join(pasta_prompts, f"{i}.txt")
  caminho_humano = os.path.join(pasta_human, f"{i}.txt")
  caminho_ia = os.path.join(pasta_ia, f"{i}.txt")

  if os.path.exists(caminho_ia):
    print(f"[{i}/100] Texto de IA já existe. Pulando...")
    continue

  if not os.path.exists(caminho_prompt) or not os.path.exists(caminho_humano):
    print(
        f"Aviso: Arquivo {i} ausente em prompts ou human. Execute a etapa 1"
        " primeiro."
    )
    continue

  with open(caminho_prompt, "r", encoding="utf-8") as f:
    prompt_texto = f.read().strip()

  with open(caminho_humano, "r", encoding="utf-8") as f:
    palavras_humano = len(f.read().split())

  length = round_to_100(palavras_humano)

  instrucao_geracao = f"""
Você é um redator acadêmico. 
Escreva uma redação/artigo em norma culta da língua portuguesa com aproximadamente {length} palavras atendendo ao seguinte tema:

TEMA: "{prompt_texto}"

DIRETRIZES:
1. Estruture o texto em múltiplos parágrafos coesos (introdução, desenvolvimento e conclusão).
2. Não inclua títulos em markdown (como # ou **), nem cabeçalhos ou notas.
3. Responda EXCLUSIVAMENTE com o texto final gerado.
"""

  sucesso = False
  tentativas = 0

  while not sucesso and tentativas < 3:
    try:
      chat_completion = client.chat.completions.create(
          messages=[{"role": "user", "content": instrucao_geracao}],
          model=MODELO,
          temperature=0.7,
      )

      texto_ia = chat_completion.choices[0].message.content.strip()

      with open(caminho_ia, "w", encoding="utf-8") as f_out:
        f_out.write(texto_ia)

      palavras_ia = len(texto_ia.split())
      print(
          f"[{i}/100] Texto IA gerado com sucesso! (Alvo: ~{length} | Real:"
          f" {palavras_ia} palavras)"
      )
      sucesso = True

      time.sleep(2.0)

    except Exception as e:
      tentativas += 1
      print(f"Erro no texto {i}: {e}. Tentando novamente em 5 segundos...")
      time.sleep(5)

print(
    f"\nEtapa 2 concluída! Todos os textos de IA foram salvos em '{pasta_ia}/'."
)