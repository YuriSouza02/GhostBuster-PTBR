import os
import re


def extrair_documentos(
    caminho_vert="brwac.vert",
    pasta_saida="../data/human",
    minimo_palavras=5000,
    limite_documentos=100,
    total_docs=3530000,
):
    os.makedirs(pasta_saida, exist_ok=True)

    re_pontuacao = re.compile(r"\s+([.,;:!?])")
    # Margem de segurança (80%) caso existam tokens compostos com espaço interno
    limite_rapido_tokens = int(minimo_palavras * 0.8)

    doc_atual = None
    paragrafo_atual = []
    frase_atual = []
    tokens_no_doc = 0
    docs_salvos = 0
    docs_lidos = 0

    print("Iniciando extração...\n")

    # Buffer de 4 MB acelera a leitura sequencial de arquivos muito grandes
    with open(
        caminho_vert, "r", encoding="utf-8", errors="ignore", buffering=4 * 1024 * 1024
    ) as f_in:
        for linha in f_in:
            linha = linha.strip()
            if not linha:
                continue

            # 1. Caso mais frequente (>90% das linhas): linha de token
            if linha[0] != "<":
                # partition() é mais rápido que split() pois para no primeiro TAB
                frase_atual.append(linha.partition("\t")[0])

            # 2. Tags ordenadas por frequência no corpus para evitar comparações inúteis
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
                tokens_no_doc = 0

            elif linha == "</doc>":
                docs_lidos += 1

                # Descarta documentos curtos antes de rodar regex ou montar o texto final
                if doc_atual and tokens_no_doc > limite_rapido_tokens:
                    texto_completo = "\n\n".join(
                        " ".join(re_pontuacao.sub(r"\1", frase) for frase in paragrafo)
                        for paragrafo in doc_atual
                    )

                    if len(texto_completo.split()) > minimo_palavras:
                        docs_salvos += 1
                        nome_arquivo = os.path.join(pasta_saida, f"{docs_salvos}.txt")
                        with open(nome_arquivo, "w", encoding="utf-8") as f_out:
                            f_out.write(texto_completo)

                        if docs_salvos % 50 == 0:
                            porcentagem = (docs_lidos / total_docs) * 100
                            print(
                                f"Salvos: {docs_salvos}/{limite_documentos} | "
                                f"Total de docs varridos: {docs_lidos} de {total_docs} ({porcentagem:.2f}%)"
                            )

                        if docs_salvos >= limite_documentos:
                            break

                doc_atual = None

    print(
        f"\nConcluído! {docs_salvos} textos salvos em '{pasta_saida}' "
        f"(Total de docs varridos: {docs_lidos} de {total_docs})."
    )


if __name__ == "__main__":
    extrair_documentos()
