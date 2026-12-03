import argparse
from collections import Counter
import math
import os
import re
import sys
import warnings
import numpy as np

# Suprime avisos de versão de bibliotecas para manter a saída do laudo limpa
warnings.filterwarnings("ignore")


# ==============================================================================
# 1. PROCESSAMENTO LINGUÍSTICO BÁSICO
# ==============================================================================
def extrair_palavras_e_frases(texto):
  frases_brutas = re.split(r"(?<=[.!?])\s+", texto.strip())
  frases_tokens = []
  todos_tokens = []

  for f in frases_brutas:
    tokens = re.findall(r"\b[a-zA-ZÀ-ÿ]+\b", f.lower())
    if tokens:
      frases_tokens.append(tokens)
      todos_tokens.extend(tokens)

  return todos_tokens, frases_tokens


# ==============================================================================
# 2. AS 4 LEIS ESTILOMÉTRICAS INDEPENDENTES (AUDITORIA NEUTRA)
# ==============================================================================
def calcular_mtld(tokens, limiar=0.72):
  """Lei de Heaps-Herdan / MTLD (McCarthy & Jarvis, 2010)."""
  if len(tokens) == 0:
    return 0.0

  def calcular_fatores(tokens_seq):
    fatores = 0.0
    tipos = set()
    total = 0
    for t in tokens_seq:
      total += 1
      tipos.add(t)
      ttr = len(tipos) / total
      if ttr <= limiar:
        fatores += 1.0
        tipos = set()
        total = 0
    if total > 0:
      ttr = len(tipos) / total
      if ttr < 1.0:
        fatores += (1.0 - ttr) / (1.0 - limiar)
    return fatores

  f_ida = calcular_fatores(tokens)
  f_volta = calcular_fatores(tokens[::-1])
  tot = (f_ida + f_volta) / 2.0
  return len(tokens) / tot if tot > 0 else float(len(tokens))


def calcular_zipf_alpha(tokens):
  """Lei de Zipf-Mandelbrot (Zipf, 1949; Mandelbrot, 1953)."""
  if len(tokens) < 15:
    return 1.0
  contagem = Counter(tokens)
  frequencias = np.array(sorted(contagem.values(), reverse=True))
  postos = np.arange(1, len(frequencias) + 1)
  slope, _ = np.polyfit(np.log(postos), np.log(frequencias), 1)
  return -slope


def calcular_entropia_shannon_frases(frases_tokens):
  """Entropia de Shannon clássica entre sentenças."""
  entropias = []
  for f in frases_tokens:
    if len(f) <= 1:
      continue
    c = Counter(f)
    n = len(f)
    h = -sum((qtd / n) * math.log2(qtd / n) for qtd in c.values())
    entropias.append(h)
  if not entropias:
    return 0.0, 0.0
  return np.mean(entropias), np.var(entropias)


def calcular_burstiness(frases_tokens):
  """Métrica de Burstiness (Variação no comprimento das frases)."""
  tamanhos = [len(f) for f in frases_tokens if len(f) > 0]
  if len(tamanhos) <= 1:
    return 0.0, 0.0, 0.0
  media = np.mean(tamanhos)
  desvio = np.std(tamanhos)
  cv = desvio / media if media > 0 else 0.0
  return media, desvio, cv


# ==============================================================================
# 3. EXTRAÇÃO DOS LOGPROBS DO SABIÁ E PREDICÃO GHOSTBUSTER
# ==============================================================================
def obter_predicao_ghostbuster(caminho_arquivo):
  """Executa o pipeline oficial de inferência do classify.py com suporte ao Sabiá GGUF."""
  try:
    from classify import predict_text

    # Executa com allow_local_llm=True para garantir geração caso falte
    prob = predict_text(caminho_arquivo, allow_local_llm=True)
    return prob, None
  except Exception as e:
    return None, str(e)


def extrair_metricas_neurais_sabia(caminho_arquivo):
  """Lê o arquivo de logprobs do Sabiá (formato: token score)

  calculando a perplexidade real e a variância de surpresa em nats.
  """
  pasta = os.path.dirname(caminho_arquivo)
  nome = os.path.splitext(os.path.basename(caminho_arquivo))[0]

  candidatos = [
      os.path.join(pasta, "logprobs", f"{nome}-sabia.txt"),
      os.path.join(pasta, "LogProbs", f"{nome}-sabia.txt"),
      os.path.join(pasta, "logprobs", f"{nome}-llama3.txt"),
  ]

  caminho_logprob = None
  for cand in candidatos:
    if os.path.exists(cand):
      caminho_logprob = cand
      break

  if caminho_logprob is None:
    return None

  try:
    scores = []
    with open(caminho_logprob, "r", encoding="utf-8", errors="ignore") as f:
      for linha in f:
        linha = linha.strip()
        if not linha:
          continue
        partes = linha.rsplit(" ", 1)
        if len(partes) == 2:
          try:
            scores.append(float(partes[1]))
          except ValueError:
            pass

    if not scores:
      return None

    vals = np.array(scores)
    media_surpresa = float(np.mean(vals))
    var_surpresa = float(np.var(vals))
    ppl = float(np.exp(media_surpresa))

    return {
        "ppl": ppl,
        "var_surpresa": var_surpresa,
        "media_surpresa": media_surpresa,
        "qtd_tokens": len(scores),
        "arquivo": os.path.basename(caminho_logprob),
    }
  except Exception:
    return None


# ==============================================================================
# 4. EXECUTOR DO LAUDO PERICIAL COM CONCILIAÇÃO
# ==============================================================================
def gerar_laudo(caminho_arquivo):
  if not os.path.exists(caminho_arquivo):
    print(f"Erro: Arquivo '{caminho_arquivo}' não encontrado.")
    sys.exit(1)

  with open(caminho_arquivo, "r", encoding="utf-8", errors="ignore") as f:
    texto = f.read().strip()

  tokens, frases_tokens = extrair_palavras_e_frases(texto)
  qtd_palavras = len(tokens)
  qtd_frases = len(frases_tokens)

  # 1. Inferência Oficial do Ghostbuster-PTBR
  prob_ia, erro_modelo = obter_predicao_ghostbuster(caminho_arquivo)

  # 2. Métricas dos Logits do Sabiá
  dados_sabia = extrair_metricas_neurais_sabia(caminho_arquivo)

  # 3. Leis Estilométricas Independentes
  mtld = calcular_mtld(tokens)
  alpha_zipf = calcular_zipf_alpha(tokens)
  media_h, var_h = calcular_entropia_shannon_frases(frases_tokens)
  media_len, std_len, cv_len = calcular_burstiness(frases_tokens)

  # 4. Avaliação Diagnóstica das Leis (Calibração Bilateral)
  # A) MTLD
  if mtld < 55.0:
    alerta_mtld = True
    diag_mtld = f"[ALERTA IA: Vocabulário estagnou precocemente]"
  elif mtld > 120.0:
    alerta_mtld = True
    diag_mtld = (
        f"[ALERTA IA: Hiper-inflação lexical não-natural]"
    )
  else:
    alerta_mtld = False
    diag_mtld = (
        f"[PADRÃO HUMANO: Vocabulário rico e equilibrado]"
    )

  # B) Zipf
  if alpha_zipf > 1.25:
    alerta_zipf = True
    diag_zipf = (
        f"[ALERTA IA: Hiper-concentração de conectivos]"
    )
  elif alpha_zipf < 0.75:
    alerta_zipf = True
    diag_zipf = (
        f"[ALERTA IA: Achatamento anômalo de decaimento]"
    )
  else:
    alerta_zipf = False
    diag_zipf = (
        f"[PADRÃO HUMANO: Decaimento de Zipf equilibrado]"
    )

  # C) Entropia
  if var_h < 0.20:
    alerta_entropia = True
    diag_entropia = (
        f"[ALERTA IA: Linha reta previsível sem picos]"
    )
  else:
    alerta_entropia = False
    diag_entropia = (
        f"[PADRÃO HUMANO: Flutuação criativa de incerteza]"
    )

  # D) Burstiness
  if std_len < 6.0 or cv_len < 0.35:
    alerta_burst = True
    diag_burst = (
        f"[ALERTA IA: Sentenças com ritmo uniforme]"
    )
  else:
    alerta_burst = False
    diag_burst = (
        f"[PADRÃO HUMANO: Sentenças com ritmo dinâmico]"
    )

  total_alertas_ia = sum(
      [alerta_mtld, alerta_zipf, alerta_entropia, alerta_burst]
  )
  total_leis_humanas = 4 - total_alertas_ia

  # 5. Montagem do Laudo Pericial
  div = "=" * 80
  sub = "-" * 80

  linhas = [
      div,
      "           LAUDO DE AUTORIA TEXTUAL           ",
      "           Sistema Ghostbuster-PTBR           ",
      div,
      f"Arquivo Analisado : {os.path.basename(caminho_arquivo)}",
      f"Extensão do Texto : {qtd_palavras} palavras | {qtd_frases} sentenças",
      sub,
      "1. CLASSIFICAÇÃO PROBABILÍSTICA GLOBAL (Modelo Treinado Ghostbuster):\n",
  ]

  if prob_ia is not None:
    diagnostico_ia = (
        "RISCO DE GERAÇÃO ARTIFICIAL"
        if prob_ia >= 0.50
        else "COMPATÍVEL COM ESCRITA HUMANA"
    )
    linhas.extend([
        f"   • Probabilidade de Texto Sintético : {prob_ia * 100:.2f}%",
        f"   • Veredito do Modelo               : [{diagnostico_ia}]",
    ])
  else:
    linhas.append(f"   • [Classificador indisponível: {erro_modelo}]")

  # linhas.extend([
  #     sub,
  #     "2. AUDITORIA ESTOCÁSTICA NEURAL (Logits e Surpresa do Sabiá):\n",
  # ])

  # if dados_sabia is not None:
  #   diag_ppl = (
  #       "[Previsibilidade alta (típico de IA)]"
  #       if dados_sabia["ppl"] < 35.0
  #       else "[Incerteza natural (típico de humano)]"
  #   )
  #   diag_var_sabia = (
  #       "[Achatamento de surpresa (típico de IA)]"
  #       if dados_sabia["var_surpresa"] < 4.5
  #       else "[Picos de novidade (típico de humano)]"
  #   )

  #   linhas.extend([
  #       f"   • Arquivo de Logprobs          : {dados_sabia['arquivo']} ({dados_sabia['qtd_tokens']} tokens)",
  #       f"   • Perplexidade Real (PPL)      : {dados_sabia['ppl']:.2f}  --> {diag_ppl}",
  #       f"   • Variância da Surpresa Neural : {dados_sabia['var_surpresa']:.4f}  --> {diag_var_sabia}",
  #       f"   • Surpresa Média por Token     : {dados_sabia['media_surpresa']:.2f} nats",
  #   ])
  # else:
  #   linhas.append(
  #       "   • [Logprobs do Sabiá não encontrados. Exibindo evidências"
  #       " estilométricas]"
  #   )

  linhas.extend([
      sub,
      "2. MÉTRICAS CALCULADAS DE FORMA INDEPENDENTE:\n",
      "",
      " A) LEI DE HEAPS-HERDAN & MTLD (Taxa de Crescimento Lexical):",
      f"    • Valor Medido           : {mtld:.2f}",
      "    • Faixa Humana Esperada  : 60.00 a 90.00 (Alerta se < 55 ou > 120)",
      f"    • Parecer Técnico        : {diag_mtld}",
      "",
      " B) LEI DE ZIPF-MANDELBROT (Concentração e Decaimento de Vocabulário):",
      f"    • Expoente Alpha (Alpha) : {alpha_zipf:.3f}",
      "    • Faixa Humana Esperada  : 0.800 a 1.200 (Alerta se < 0.75 ou >"
      " 1.25)",
      f"    • Parecer Técnico        : {diag_zipf}",
      "",
      " C) ENTROPIA DE SHANNON (Incerteza Local Sentença a Sentença):",
      f"    • Variância de Entropia  : {var_h:.4f} (Média: {media_h:.2f} bits)",
      "    • Faixa Humana Esperada  : Variância > 0.2500",
      f"    • Parecer Técnico        : {diag_entropia}",
      "",
      " D) MÉTRICA DE BURSTINESS (Dinâmica no Ritmo das Sentenças):",
      f"    • Desvio Padrão Sentenças: {std_len:.2f} palavras (Média:"
      f" {media_len:.1f} pal/frase)",
      f"    • Coef. de Variação (CV) : {cv_len:.2f} (Faixa humana esperada: CV"
      " > 0.40)",
      f"    • Parecer Técnico        : {diag_burst}",
      sub,
      
  ])

# ==============================================================================
  # 4. SÍNTESE DINÂMICA E CONCILIAÇÃO METODOLÓGICA (SEM AFIRMAÇÕES INCERTAS)
  # ==============================================================================
  linhas.extend([
      sub,
      "4. SÍNTESE E PARECER PEDAGÓGICO (Apoio à decisão docente):",
  ])

  # Mapeia dinamicamente apenas as leis que REALMENTE acusaram anomalia
  alertas_disparados = []
  padroes_humanos = []

  if alerta_mtld:
    alertas_disparados.append(
        f"Taxa de Crescimento Lexical / MTLD ({mtld:.1f})"
    )
  else:
    padroes_humanos.append(f"Taxa de Crescimento Lexical / MTLD ({mtld:.1f})")

  if alerta_zipf:
    alertas_disparados.append(
        f"Distribuição de Frequência / Zipf Alpha ({alpha_zipf:.3f})"
    )
  else:
    padroes_humanos.append(
        f"Distribuição de Frequência / Zipf Alpha ({alpha_zipf:.3f})"
    )

  if alerta_entropia:
    alertas_disparados.append(
        f"Variância de Incerteza / Entropia ({var_h:.4f})"
    )
  else:
    padroes_humanos.append(f"Variância de Incerteza / Entropia ({var_h:.4f})")

  if alerta_burst:
    alertas_disparados.append(
        f"Uniformidade no Ritmo de Sentenças / Burstiness (CV={cv_len:.2f})"
    )
  else:
    padroes_humanos.append(
        f"Dinâmica no Ritmo de Sentenças / Burstiness (CV={cv_len:.2f})"
    )

  ghost_diz_ia = prob_ia is not None and prob_ia >= 0.50
  ghost_diz_humano = prob_ia is not None and prob_ia < 0.50

  texto_alertas = (
      "\n     • " + "\n     • ".join(alertas_disparados)
      if alertas_disparados
      else "Nenhum alerta disparado."
  )
  texto_humanos = (
      "\n     • " + "\n     • ".join(padroes_humanos)
      if padroes_humanos
      else "Nenhum indicador em faixa humana."
  )

  # CASO 1: CONVERGÊNCIA PARA IA
  if ghost_diz_ia and total_alertas_ia >= 3:
    parecer = (
        "[+] CONVERGÊNCIA PLENA DE GERAÇÃO ARTIFICIAL:\n"
        f"O classificador do Ghostbuster apontou alta probabilidade de texto"
        f" sintético ({prob_ia*100:.1f}%),\n"
        f"convergindo com {total_alertas_ia} de 4 leis quantitativas avaliadas"
        " independentemente.\n\n"
        "   Alertas específicos confirmados neste documento:"
        f" {texto_alertas}\n\n"
        "Recomenda-se entrevista pedagógica solicitando ao estudante a"
        " elucidação oral dos argumentos."
    )

  # CASO 2: CONVERGÊNCIA PARA HUMANO
  elif ghost_diz_humano and total_alertas_ia <= 1:
    parecer = (
        "[+] CONVERGÊNCIA DE ESCRITA HUMANA AUTÊNTICA:\n"
        f"Todas as evidências convergem para autoria autêntica (Probabilidade IA:"
        f" {prob_ia*100:.1f}%).\n"
        f"O texto manteve conformidade com parâmetros normativos humanos em"
        f" {total_leis_humanas} de 4 leis.\n"
        f"   Indicadores em conformidade humana: {texto_humanos}\n\n"
        "Documento estatisticamente compatível com produção autoral humana."
    )

  # CASO 3: CONFLITO - RISCO DE FALSO POSITIVO
  elif ghost_diz_ia and total_leis_humanas >= 3:
    parecer = (
        "[!] RESULTADO CONFLITANTE -- ALERTA DE FALSO POSITIVO POTENCIAL:\n"
        f"O classificador neural apontou probabilidade elevada ({prob_ia*100:.1f}%),"
        " contudo\n"
        f"{total_leis_humanas} das 4 leis estilométricas apresentaram PADRÃO"
        " HUMANO estrito:\n"
        f"   Indicadores humanos preservados: {texto_humanos}\n\n"
        "CABÍVEL VERIFICAÇÃO À PARTE PELO DOCENTE. Não se recomenda"
        " penalização automática,\n"
        "pois o documento exibe características de aluno humano redigindo em"
        " registro formal/técnico."
    )

  # CASO 4: CONFLITO - RISCO DE EVASÃO OU ESCRITA HÍBRIDA
  elif ghost_diz_humano and total_alertas_ia >= 3:
    parecer = (
        "[!] RESULTADO CONFLITANTE -- POSSÍVEL PARÁFRASE OU TEXTO HÍBRIDO:\n"
        f"A probabilidade global do classificador foi baixa ({prob_ia*100:.1f}%),"
        " porém foram\n"
        f"detectadas anomalias características de geração sintética em"
        f" {total_alertas_ia} leis:\n"
        f"   Anomalias identificadas: {texto_alertas}\n\n"
        "CABÍVEL VERIFICAÇÃO À PARTE. O documento pode ter sido gerado por IA"
        " e parcialmente\n"
        "editado para reduzir a pontuação do detector probabilístico."
    )

  # CASO 5: INDÍCIOS MISTOS
  else:
    parecer = (
        "[-] INDÍCIOS MISTOS DE AUTORIA (RESULTADO INCONCLUSIVO):\n"
        f"O documento exibe indicadores divididos (Probabilidade IA:"
        f" {prob_ia*100:.1f}% se disponível).\n"
        f"   • Leis com alerta de IA ({total_alertas_ia}/4):"
        f" {texto_alertas}\n"
        f"   • Leis com padrão humano ({total_leis_humanas}/4):"
        f" {texto_humanos}\n\n"
        "Recomenda-se leitura atenta pelo docente em trechos argumentativos"
        " centrais."
    )

  linhas.append(parecer)
  linhas.append(div)

  texto_final = "\n".join(linhas)
  print(texto_final)

  # # Salva o arquivo de laudo pericial em disco
  # nome_saida = (
  #     f"laudo_{os.path.splitext(os.path.basename(caminho_arquivo))[0]}.txt"
  # )
  # with open(nome_saida, "w", encoding="utf-8") as f_out:
  #   f_out.write(texto_final)

  # print(f"\n[+] Laudo pericial exportado para: '{nome_saida}'")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Gerador de Laudo Pericial Integrado Ghostbuster-PTBR"
  )
  parser.add_argument(
    "--file",
    type=str,
    default="data/human/h1.txt",
    help="Caminho do arquivo de texto a ser periciado.",
  )
  args = parser.parse_args()

  gerar_laudo(args.file)