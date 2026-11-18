"""
Diretório: text | Arquivo: gerar_prompts.py
Propósito: Gera prompts ou temas dissertativos em português a partir de textos humanos, usando a API da Groq, para servir como entrada na geração de textos por IA.
"""

import os
import time
from groq import Groq

CHAVE_API_GROQ = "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"
MODELO = "openai/gpt-oss-120b"

client = Groq(api_key=CHAVE_API_GROQ)

pasta_human = "../data/human"
pasta_prompts = "../data/prompts"

os.makedirs(pasta_prompts, exist_ok=True)

if not os.path.exists(pasta_human):
    print(f"Erro: A pasta '{pasta_human}' não foi encontrada.")
    exit()

arquivos_txt = [f for f in os.listdir(pasta_human) if f.endswith(".txt")]
total_arquivos = len(arquivos_txt)

if total_arquivos == 0:
    print(f"Aviso: Nenhum arquivo .txt encontrado na pasta '{pasta_human}'.")
    exit()

print(f"--- ETAPA 1 (GHOSTBUSTER): GERANDO PROMPTS COM {MODELO} ---")
print(f"Total de textos humanos encontrados: {total_arquivos}\n")

for i in range(1, total_arquivos + 1):
    caminho_humano = os.path.join(pasta_human, f"h{i}.txt")
    # AQUI FOI ADICIONADO O "p" NO NOME DO ARQUIVO DE PROMPT
    caminho_prompt = os.path.join(pasta_prompts, f"p{i}.txt")

    if os.path.exists(caminho_prompt):
        print(f"[{i}/{total_arquivos}] Prompt p{i}.txt já existe. Pulando...")
        continue

    if not os.path.exists(caminho_humano):
        print(f"Aviso: Arquivo humano {caminho_humano} não encontrado!")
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

            print(f'[{i}/{total_arquivos}] Prompt p{i}.txt gerado a partir de h{i}.txt: "{prompt_gerado[:60]}..."')
            sucesso = True

            time.sleep(2.0)

        except Exception as e:
            tentativas += 1
            print(f"Erro no texto h{i}: {e}. Tentando novamente em 5 segundos...")
            time.sleep(5)

print(
    f"\nEtapa 1 concluída! Todos os {total_arquivos} prompts foram salvos em '{pasta_prompts}/'."
)