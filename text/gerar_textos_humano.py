import os
import re


def eh_texto_valido(texto, palavras):
  """Filtra aberrações estruturais da internet (tabelas de preços,

  códigos de programação, URLs e páginas desformatadas).
  """
  n_palavras = len(palavras)
  if n_palavras == 0:
    return False

  # 1. Filtro de Números/Tabelas: descarta se mais de 8% dos caracteres forem números
  total_chars = len(texto)
  digitos = sum(c.isdigit() for c in texto)
  if (digitos / total_chars) > 0.08:
    return False

  # 2. Filtro de Comprimento Médio de Palavra (descarta URLs ou listas de siglas)
  tam_medio = sum(len(p) for p in palavras) / n_palavras
  if tam_medio < 3.5 or tam_medio > 8.5:
    return False

  return True


def extrair_documentos(
    caminho_vert=None,
    pasta_saida=None,
    minimo_palavras=300,
    maximo_palavras=800,
    limite_documentos=100,
):
  # Resolve o caminho do brwac.vert e da pasta de saída
  if caminho_vert is None:
    if os.path.exists("brwac.vert"):
      caminho_vert = "brwac.vert"
      pasta_saida = pasta_saida or "../data/human"
    elif os.path.exists(os.path.join("text", "brwac.vert")):
      caminho_vert = os.path.join("text", "brwac.vert")
      pasta_saida = pasta_saida or "data/human"
    else:
      raise FileNotFoundError(
          "Arquivo 'brwac.vert' não encontrado na pasta atual nem em 'text/'!"
      )

  pasta_saida = pasta_saida or "data/human"
  os.makedirs(pasta_saida, exist_ok=True)

  re_pontuacao = re.compile(r"\s+([.,;:!?])")
  re_parenteses_abre = re.compile(r"([\(\[\{])\s+")
  re_parenteses_fecha = re.compile(r"\s+([\)\]\}])")

  doc_atual = []
  paragrafo_atual = []
  frase_atual = []
  tokens_no_doc = 0
  docs_salvos = 0
  docs_lidos = 0

  print(f"Iniciando extração de '{caminho_vert}'...")
  print(f"Meta: {limite_documentos} textos de {minimo_palavras} a {maximo_palavras} palavras.")
  print(f"Destino: '{pasta_saida}'\n")

  with open(
      caminho_vert,
      "r",
      encoding="utf-8",
      errors="ignore",
      buffering=8 * 1024 * 1024,
  ) as f_in:
    for linha in f_in:
      linha = linha.strip()
      if not linha:
        continue

      # Linha de token (não é tag XML)
      if linha[0] != "<":
        frase_atual.append(linha.partition("\t")[0])

      elif linha == "</s>":
        if frase_atual:
          paragrafo_atual.append(" ".join(frase_atual))
          tokens_no_doc += len(frase_atual)
          frase_atual = []

      elif linha == "<s>":
        frase_atual = []

      elif linha == "</p>":
        if paragrafo_atual and doc_atual is not None:
          doc_atual.append(paragrafo_atual)
          paragrafo_atual = []

      elif linha == "<p>":
        paragrafo_atual = []

      elif linha.startswith("<doc "):
        doc_atual = []
        paragrafo_atual = []
        frase_atual = []
        tokens_no_doc = 0

      elif linha == "</doc>":
        docs_lidos += 1

        # Filtro estrutural: pelo menos 3 parágrafos e tamanho mínimo estimado
        if (
            doc_atual
            and len(doc_atual) >= 3
            and (tokens_no_doc >= int(minimo_palavras * 0.8))
        ):
          paragrafos_formatados = []
          for par in doc_atual:
            p_texto = " ".join(par)
            p_texto = re_pontuacao.sub(r"\1", p_texto)
            p_texto = re_parenteses_abre.sub(r"\1", p_texto)
            p_texto = re_parenteses_fecha.sub(r"\1", p_texto)
            paragrafos_formatados.append(p_texto)

          texto_completo = "\n\n".join(paragrafos_formatados).strip()
          palavras = texto_completo.split()
          qtd_palavras = len(palavras)

          # Checagem de intervalo de palavras e filtro de sanidade
          if minimo_palavras <= qtd_palavras <= maximo_palavras:
            if eh_texto_valido(texto_completo, palavras):
              docs_salvos += 1
              caminho_arquivo = os.path.join(
                  pasta_saida, f"{docs_salvos}.txt"
              )
              with open(caminho_arquivo, "w", encoding="utf-8") as f_out:
                f_out.write(texto_completo)

              print(
                  f"[{docs_salvos}/{limite_documentos}] Salvo documento"
                  f" {docs_salvos}.txt ({qtd_palavras} palavras) | Lidos:"
                  f" {docs_lidos}"
              )

              if docs_salvos >= limite_documentos:
                break

        doc_atual = None

  print(
      f"\nFinalizado com sucesso! {docs_salvos} textos salvos em '{pasta_saida}'."
  )


if __name__ == "__main__":
  extrair_documentos()