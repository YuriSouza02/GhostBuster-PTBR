"""
Extração e engenharia de características para o GhostBuster-PTBR.

Fornece funções para ler arquivos de log-probabilidade, calcular estatísticas manuais
de classificação (outliers, diferenças entre modelos, tamanhos de token), normalizar
matrizes de dados e selecionar características simbólicas por validação cruzada.
"""

import hashlib
import os
import numpy as np
import tqdm
from nltk import ngrams
from utils.score import k_fold_score, nested_cv_score


def get_logprobs(file):
    """
    Lê um arquivo de log-probabilidade e retorna um vetor numpy com os valores -log(p)
    de cada token, usados como sinais de surpresa do modelo; valores mais altos indicam
    tokens improváveis segundo o modelo de linguagem.
    """
    logprobs = []
    with open(file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ")
            if len(parts) < 2:
                continue
            try:
                logprobs.append(float(parts[1]))
            except ValueError:
                continue
    return np.array(logprobs, dtype=np.float64)


def get_tokens(file):
    """
    Extrai a lista de tokens (subpalavras) de um arquivo de log-probabilidade, preservando
    a ordem original para uso posterior no cálculo de tamanhos de palavra WordPiece.
    """
    with open(file, encoding="utf-8") as f:
        tokens = [line.split(" ")[0] for line in f if line.strip() and len(line.split(" ")) >= 2]
    return tokens


def get_token_len(tokens):
    """
    Calcula o tamanho em sub-tokens de cada palavra usando o padrão WordPiece do BERTimbau,
    onde tokens de continuação iniciam com '##'; usado para capturar diferença de granularidade
    entre tokenização humana e de máquina.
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


def score_ngram(doc, model, tokenizer, n=3):
    """
    Calcula a probabilidade de cada n-grama do documento usando um modelo estatístico de
    n-gramas e um tokenizador, retornando um vetor de scores que mede a fluência linguística.
    """
    scores = []
    tokens = tokenizer(doc.strip()) if callable(tokenizer) else tokenizer
    if isinstance(tokens, dict) and "input_ids" in tokens:
        tokens = tokens["input_ids"]
    if len(tokens) < n:
        return np.array([0.0])
    padded = [0] * (n - 1) + list(tokens)
    for i in range(len(padded) - n + 1):
        scores.append(model.n_gram_probability(tuple(padded[i : i + n])))
    return np.array(scores)


def normalize(data, mu=None, sigma=None, ret_mu_sigma=False):
    """
    Normaliza uma matriz de dados aplicando (x - mu) / sigma, com proteção contra
    desvio padrão zero para evitar divisão por zero em colunas constantes.
    """
    if mu is None:
        mu = np.mean(data, axis=0)
    if sigma is None:
        raw_std = np.std(data, axis=0)
        sigma = np.where(raw_std != 0, raw_std, 1.0)
    result = (data - mu) / sigma
    return (result, mu, sigma) if ret_mu_sigma else result


def convert_file_to_logprob_file(file_name, model):
    """
    Constrói o caminho do arquivo de logprobs associado a um texto e modelo específico,
    usado para localizar os arquivos de probabilidade pré-calculados no disco.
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
    Calcula oito características manuais de classificação a partir dos vetores de
    log-probabilidade (contagem de outliers, médias de outliers, diferenças entre
    modelos e tamanhos de token), capturando padrões de surpresa e fluência que diferenciam
    textos humanos de gerados por IA.
    """
    llama3 = np.asarray(llama3_logprobs, dtype=np.float64)
    sabia = np.asarray(sabia_logprobs, dtype=np.float64)

    # Outliers: tokens com -log(p) > 3 (p < ~0.05), improváveis segundo o modelo
    outliers = llama3[llama3 > 3]
    X = [float(len(outliers))]

    def _mean_top_bottom(values, n=25):
        if len(values) == 0:
            return 0.0, 0.0
        sorted_v = np.sort(values)[::-1]
        padded = np.zeros(2 * n, dtype=np.float64)
        k = min(len(sorted_v), 2 * n)
        padded[:k] = sorted_v[:k]
        return float(np.mean(padded[:n])), float(np.mean(padded[n:]))

    mean_out_top, mean_out_bot = _mean_top_bottom(outliers)
    X.append(mean_out_top)
    X.append(mean_out_bot)

    # Diferença entre modelos: alinha vetores truncando ao menor comprimento comum
    min_len = min(len(llama3), len(sabia))
    if min_len > 0:
        diffs = np.sort(llama3[:min_len] - sabia[:min_len])[::-1]
    else:
        diffs = np.array([], dtype=np.float64)
    mean_diff_top, mean_diff_bot = _mean_top_bottom(diffs)
    X.append(mean_diff_top)
    X.append(mean_diff_bot)

    # Tamanho de token (WordPiece): quantos sub-tokens compõem cada palavra
    token_lens = np.asarray(get_token_len(tokens), dtype=np.float64)
    mean_len_top, mean_len_bot = _mean_top_bottom(token_lens)
    X.append(mean_len_top)
    X.append(mean_len_bot)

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
    Seleciona iterativamente as melhores características simbólicas por forward selection,
    utilizando validação cruzada aninhada (nested CV) para evitar vazamento de dados
    (data leakage) entre a seleção de features e a estimativa de desempenho.
    """
    if to_normalize:
        normalized_exp_to_data = {key: normalize(val) for key, val in exp_to_data.items()}
    else:
        normalized_exp_to_data = exp_to_data

    def get_data(*exp):
        return np.concatenate([normalized_exp_to_data[e] for e in exp], axis=1)

    val_exp = list(exp_to_data.keys())
    curr = 0.0
    best_features = []
    i = 0

    while val_exp:
        best_score, best_exp = -1.0, ""

        iterator = tqdm.tqdm(val_exp) if verbose else val_exp
        for exp in iterator:
            score = nested_cv_score(
                get_data(*best_features, exp), labels, indices=indices
            )
            if score > best_score:
                best_score = score
                best_exp = exp

        if verbose:
            print(
                f"Iteração {i}, Score Atual: {curr}, "
                f"Melhor Feature: {best_exp}, Novo Score: {best_score}"
            )

        if best_score <= curr:
            break
        best_features.append(best_exp)
        val_exp.remove(best_exp)
        curr = best_score
        i += 1

    return best_features


def compute_text_hash(text: str) -> str:
    """
    Calcula um hash SHA-256 do conteúdo do texto, usado para detectar se um arquivo
    de logprobs está desatualizado (stale) em relação ao texto de origem.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_logprob_freshness(logprob_file: str, source_text: str, model_name: str) -> bool:
    """
    Verifica se um arquivo de logprobs ainda está atualizado em relação ao texto de origem.
    Compara o hash SHA-256 do texto armazenado em um arquivo sidecar (<logprob_file>.hash)
    com o hash do texto atual. Retorna True se estiver atualizado, False caso contrário.
    """
    hash_file = logprob_file + ".hash"
    current_hash = compute_text_hash(source_text)

    if not os.path.exists(hash_file):
        return False

    try:
        with open(hash_file, "r", encoding="utf-8") as f:
            stored = f.read().strip()
        # Formato esperado: "<hash>|<model_name>"
        parts = stored.split("|", 1)
        if len(parts) != 2:
            return False
        stored_hash, stored_model = parts
        return stored_hash == current_hash and stored_model == model_name
    except Exception:
        return False


def save_logprob_freshness(logprob_file: str, source_text: str, model_name: str):
    """
    Salva o hash do texto de origem e o nome do modelo em um arquivo sidecar
    (<logprob_file>.hash) para validação posterior de atualidade (freshness).
    """
    current_hash = compute_text_hash(source_text)
    hash_file = logprob_file + ".hash"
    with open(hash_file, "w", encoding="utf-8") as f:
        f.write(f"{current_hash}|{model_name}")
