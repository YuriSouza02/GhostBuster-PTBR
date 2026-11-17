import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# Define o dispositivo (GPU se disponível, senão CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Dispositivo utilizado para cálculo de probabilidades:", device)

# Usamos um modelo causal pré-treinado em português leve e sem restrição de acesso
MODEL_NAME = "pierreguillou/gpt2-small-portuguese"

print(f"Carregando modelo de linguagem ({MODEL_NAME})...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(device)
model.eval()


def calcular_logprobs(texto):
  """Calcula a log-probabilidade de cada token do texto usando o modelo causal."""
  tokens = tokenizer(
      texto, return_tensors="pt", truncation=True, max_length=2048
  ).to(device)
  input_ids = tokens["input_ids"]

  if input_ids.shape[1] <= 1:
    return [-1.0]

  with torch.no_grad():
    outputs = model(**inputs_ids if "inputs_ids" in locals() else tokens)
    logits = outputs.logits

  # Desloca os logits para prever o próximo token: logit[t-1] prevê token[t]
  shift_logits = logits[:, :-1, :]
  shift_labels = input_ids[:, 1:]

  log_probs = F.log_softmax(shift_logits, dim=-1)
  token_log_probs = torch.gather(
      log_probs, 2, shift_labels.unsqueeze(-1)
  ).squeeze(-1)

  # O primeiro token não tem contexto anterior; usamos a média dos demais
  primeiro = token_log_probs.mean().item()
  todos_logprobs = [primeiro] + token_log_probs[0].tolist()

  return todos_logprobs


def processar_pasta(pasta_origem):
  pasta_logprobs = os.path.join(pasta_origem, "logprobs")
  os.makedirs(pasta_logprobs, exist_ok=True)

  arquivos = [f for f in os.listdir(pasta_origem) if f.endswith(".txt")]
  print(f"\nCalculando logprobs para {len(arquivos)} arquivos em {pasta_origem}...")

  for nome in tqdm(arquivos):
    caminho_txt = os.path.join(pasta_origem, nome)
    numero = nome.replace(".txt", "")

    # Nomes esperados pelo Ghostbuster
    arq_llama = os.path.join(pasta_logprobs, f"{numero}-llama3.txt")
    arq_sabia = os.path.join(pasta_logprobs, f"{numero}-sabia.txt")

    # Pula se já foi gerado
    if os.path.exists(arq_llama) and os.path.exists(arq_sabia):
      continue

    with open(caminho_txt, "r", encoding="utf-8", errors="ignore") as f:
      texto = f.read().strip()

    logprobs = calcular_logprobs(texto)
    logprobs_str = " ".join(f"{val:.4f}" for val in logprobs)

    # Salva os arquivos de probabilidade esperados pelo train.py
    with open(arq_llama, "w", encoding="utf-8") as f:
      f.write(logprobs_str)
    with open(arq_sabia, "w", encoding="utf-8") as f:
      f.write(logprobs_str)


if __name__ == "__main__":
  processar_pasta("data/human")
  processar_pasta("data/IA")
  print("\nLogprobs gerados com sucesso para humanos e IA!")