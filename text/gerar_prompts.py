import os
import time
from groq import Groq

# ==============================================================================
# COLE SUA CHAVE DA GROQ AQUI (começa com gsk_...):
CHAVE_API_GROQ = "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"
MODELO = "openai/gpt-oss-120b"
# ==============================================================================

client = Groq(api_key=CHAVE_API_GROQ)

pasta_human = "data/human"
pasta_prompts = "data/prompts"

os.makedirs(pasta_prompts, exist_ok=True)

print(f"--- ETAPA 1 (GHOSTBUSTER): GERANDO PROMPTS COM {MODELO} ---\n")

for i in range(1, 101):
  caminho_humano = os.path.join(pasta_human, f"{i}.txt")
  caminho_prompt = os.path.join(pasta_prompts, f"{i}.txt")

  if os.path.exists(caminho_prompt):
    print(f"[{i}/100] Prompt já existe. Pulando...")
    continue

  if not os.path.exists(caminho_humano):
    print(f"Aviso: Arquivo {caminho_humano} não encontrado!")
    continue

  with open(caminho_humano, "r", encoding="utf-8") as f:
    doc = f.read().strip()

  doc_resumo = " ".join(doc.split()[:300])

  instrucao = f"""
Com base no texto a seguir, elabore um comando de redação (prompt) ou tema dissertativo conciso e direto em português que resuma o assunto principal desse texto.

REGRAS:
1. Responda APENAS com o tema/comando em uma ou duas frases.
2. Não inclua introduções como "Aqui está o prompt:", nem use aspas desnecessárias.

TEXTO:
{doc_resumo}
"""

  sucesso = False
  tentativas = 0

  while not sucesso and tentativas < 3:
    try:
      chat_completion = client.chat.completions.create(
          messages=[{"role": "user", "content": instrucao}],
          model=MODELO,
          temperature=0.5,
      )

      prompt_gerado = (
          chat_completion.choices[0].message.content.strip().replace('"', "")
      )

      with open(caminho_prompt, "w", encoding="utf-8") as f_out:
        f_out.write(prompt_gerado)

      print(f"[{i}/100] Prompt gerado: \"{prompt_gerado[:60]}...\"")
      sucesso = True

      # Pausa de 2 segundos para respeitar o limite de requisições por minuto
      time.sleep(2.0)

    except Exception as e:
      tentativas += 1
      print(f"Erro no texto {i}: {e}. Tentando novamente em 5 segundos...")
      time.sleep(5)

print(
    f"\nEtapa 1 concluída! Todos os prompts foram salvos em '{pasta_prompts}/'."
)