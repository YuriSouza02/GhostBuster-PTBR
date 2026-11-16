"""
Modificações:
1. Modelos OpenAI ('davinci', 'ada') substituídos pelos focados no projeto em português ('llama3', 'sabia').
2. Token de padding no score_ngram ajustado do GPT-2 (50256) para o BERTimbau (0).
3. Detecção de limites de palavras (get_token_len) adaptada de BPE ('Ġ') para WordPiece ('##'), que é o padrão do BERTimbau.
4. Tradução dos comentários e docstrings para português e limpeza de comentários não essenciais.
5. get_logprobs() agora retorna os valores brutos -log(p) do arquivo (não aplica np.exp), permitindo detecção correta de outliers em t_featurize_logprobs().
6. get_logprobs() adicionou encoding='utf-8' e proteção contra linhas vazias/malformadas.
7. t_featurize_logprobs() usa padding explícito em vez de mutação in-place de listas.
"""

import numpy as np
import os
import tqdm
from nltk import ngrams
from utils.score import k_fold_score


def get_logprobs(file):
    """
    Retorna um vetor contendo todas as log-probabilidades extraídas de um arquivo de logprobs.
    Os valores armazenados no arquivo são -log(p) (positivos), onde valores mais altos
    indicam tokens mais surpreendentes/improváveis.
    """
    logprobs = []

    with open(file, encoding="utf-8") as f:
        for line in f.read().strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split(" ")
            if len(parts) < 2:
                continue
            logprobs.append(float(parts[1]))

    return np.array(logprobs)


def get_tokens(file):
    """
    Retorna uma lista com todos os tokens extraídos de um determinado arquivo de logprobs.
    """
    with open(file, encoding="utf-8") as f:
        tokens = list(map(lambda x: x.split(" ")[0], f.read().strip().split("\n")))
    return tokens


def get_token_len(tokens):
    """
    Retorna um vetor representando o tamanho (em quantidade de tokens) de cada palavra.
    Adaptado para o padrão WordPiece do BERTimbau (onde continuações começam com '##').
    """
    tokens_len = []
    curr = 0

    for token in tokens:
        if not token.startswith("##"):
            tokens_len.append(curr)
            curr = 1
        else:
            curr += 1

    return np.array(tokens_len)


def score_ngram(doc, model, tokenizer, n=3, strip_first=False):
    """
    Retorna um vetor com as probabilidades de n-gramas do documento fornecido, utilizando o tokenizador e o modelo.
    """
    scores = []
    if strip_first:
        doc = " ".join(doc.split()[:1000])

    # 0 é o ID do token [PAD] no BERTimbau
    for i in ngrams((n - 1) * [0] + tokenizer(doc.strip()), n):
        scores.append(model.n_gram_probability(i))

    return np.array(scores)


def normalize(data, mu=None, sigma=None, ret_mu_sigma=False):
    """
    Normaliza a matriz de dados fornecida, onde a primeira dimensão corresponde ao número de exemplos.
    """
    if mu is None:
        mu = np.mean(data, axis=0)
    if sigma is None:
        raw_std = np.std(data, axis=0)
        sigma = np.ones_like(raw_std)
        sigma[raw_std != 0] = raw_std[raw_std != 0]

    if ret_mu_sigma:
        return (data - mu) / sigma, mu, sigma
    else:
        return (data - mu) / sigma


def convert_file_to_logprob_file(file_name, model):
    """
    Gera o caminho para o arquivo de logprobs correspondente, substituindo a extensão e adicionando o modelo.
    Exemplo: convert_file_to_logprob_file("data/test.txt", "llama3") -> "data/logprobs/test-llama3.txt"
    """
    directory = os.path.dirname(file_name)
    base_name = os.path.basename(file_name)

    file_name_without_ext = os.path.splitext(base_name)[0]
    logprob_directory = os.path.join(directory, "logprobs")

    logprob_file_name = f"{file_name_without_ext}-{model}.txt"
    logprob_file_path = os.path.join(logprob_directory, logprob_file_name)

    return logprob_file_path


def t_featurize_logprobs(llama3_logprobs, sabia_logprobs, tokens):
    """
    Constrói as características manuais de classificação (outliers, diferenças de modelo e tamanhos de tokens) baseando-se nos vetores de log-probabilidades.
    """
    X = []

    # Outliers: tokens com -log(p) > 3 (p < ~0.05), ou seja, tokens improváveis segundo o modelo
    outliers = [lp for lp in llama3_logprobs if lp > 3]

    X.append(len(outliers))
    padded_outliers = outliers + [0] * (50 - len(outliers))
    X.append(np.mean(padded_outliers[:25]))
    X.append(np.mean(padded_outliers[25:50]))

    # Os dois modelos tokenizam o mesmo texto de formas diferentes, resultando
    # em vetores de log-probabilidades com tamanhos distintos. Alinha os vetores
    # truncando ambos ao menor comprimento antes de subtrair elemento a elemento.
    min_len = min(len(llama3_logprobs), len(sabia_logprobs))
    diffs = sorted(llama3_logprobs[:min_len] - sabia_logprobs[:min_len], reverse=True)
    padded_diffs = diffs + [0] * (50 - min(50, len(diffs)))
    X.append(np.mean(padded_diffs[:25]))
    X.append(np.mean(padded_diffs[25:]))

    token_len = sorted(get_token_len(tokens), reverse=True)
    padded_token_len = token_len + [0] * (50 - min(50, len(token_len)))
    X.append(np.mean(padded_token_len[:25]))
    X.append(np.mean(padded_token_len[25:]))

    return X


def t_featurize(file, num_tokens=2048):
    """
    Lê os arquivos extraídos no disco e constrói o vetor de características base padronizado para um documento.
    """
    llama3_file = convert_file_to_logprob_file(file, "llama3")
    sabia_file = convert_file_to_logprob_file(file, "sabia")

    llama3_logprobs = get_logprobs(llama3_file)[:num_tokens]
    sabia_logprobs = get_logprobs(sabia_file)[:num_tokens]
    tokens = get_tokens(llama3_file)[:num_tokens]

    return t_featurize_logprobs(llama3_logprobs, sabia_logprobs, tokens)


def select_features(exp_to_data, labels, verbose=True, to_normalize=True, indices=None):
    """
    Filtra e seleciona as melhores características de forma iterativa avaliando o ganho preditivo na validação cruzada.
    """
    if to_normalize:
        normalized_exp_to_data = {}
        for key in exp_to_data:
            normalized_exp_to_data[key] = normalize(exp_to_data[key])
    else:
        normalized_exp_to_data = exp_to_data

    def get_data(*exp):
        return np.concatenate([normalized_exp_to_data[e] for e in exp], axis=1)

    val_exp = list(exp_to_data.keys())
    curr = 0
    best_features = []
    i = 0

    while val_exp:
        best_score, best_exp = -1, ""

        for exp in tqdm.tqdm(val_exp) if verbose else val_exp:
            score = k_fold_score(
                get_data(*best_features, exp), labels, k=5, indices=indices
            )

            if score > best_score:
                best_score = score
                best_exp = exp

        if verbose:
            print(f"Iteração {i}, Score Atual: {curr}, \
                Melhor Feature: {best_exp}, Novo Score: {best_score}")

        if best_score <= curr:
            break
        else:
            best_features.append(best_exp)
            val_exp.remove(best_exp)
            curr = best_score

        i += 1

    return best_features
