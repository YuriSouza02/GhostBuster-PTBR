"""
Diretório: utils | Arquivo: featurize.py
Propósito: Extrai e engenheira características para o GhostBuster-PTBR, incluindo leitura de log-probabilidades, normalização de dados e seleção de características simbólicas.
"""

import hashlib
import math
import os

import numpy as np
import tqdm

from utils.score import nested_cv_score


def get_logprobs_and_tokens(file, max_tokens=None):
    """
    O que faz: Lê um arquivo de log-probabilidade em uma única passagem pelo disco, extraindo simultaneamente os valores -log(p) e os tokens de subpalavras.
    Por que faz: Evita abrir e percorrer o mesmo arquivo duas vezes, otimizando o uso de disco e memória.
    """
    if max_tokens is not None and max_tokens <= 0:
        return np.asarray([], dtype=np.float64), []

    logprobs = []
    tokens = []
    with open(file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            if len(parts) < 2:
                continue
            try:
                lp = float(parts[1])
                if not math.isfinite(lp):
                    continue
                tokens.append(parts[0])
                logprobs.append(lp)
                if max_tokens is not None and len(logprobs) >= max_tokens:
                    break
            except ValueError:
                continue
    return np.asarray(logprobs, dtype=np.float64), tokens


def get_logprobs(file, max_tokens=None):
    """
    O que faz: Lê um arquivo de log-probabilidade e retorna um vetor numpy com os valores -log(p) de cada token.
    Por que faz: Fornece os sinais de surpresa do modelo de linguagem, usados como características para classificação.
    """
    return get_logprobs_and_tokens(file, max_tokens=max_tokens)[0]


def get_tokens(file, max_tokens=None):
    """
    O que faz: Extrai a lista de tokens (subpalavras) de um arquivo de log-probabilidade, preservando a ordem original.
    Por que faz: Fornece os tokens brutos para uso posterior no cálculo de tamanhos de palavra e n-gramas.
    """
    return get_logprobs_and_tokens(file, max_tokens=max_tokens)[1]


def get_token_len(tokens):
    """
    O que faz: Calcula o tamanho em sub-tokens de cada palavra, suportando tanto WordPiece ('##' para continuações) quanto SentencePiece ('▁' para início de palavra, usado pelo Sabiá).
    Por que faz: Captura a diferença de granularidade entre tokenização humana e de máquina, usada como característica de classificação.
    """
    if not tokens:
        return np.array([], dtype=np.int64)

    is_wordpiece = any(t.startswith("##") for t in tokens)
    is_sentencepiece = not is_wordpiece and any(t.startswith("▁") for t in tokens)

    tokens_len = []
    curr = 0
    for token in tokens:
        if is_wordpiece:
            is_new_word = not token.startswith("##")
        elif is_sentencepiece:
            is_new_word = token.startswith("▁")
        else:
            is_new_word = True

        if is_new_word:
            if curr > 0:
                tokens_len.append(curr)
            curr = 1
        else:
            curr += 1

    if curr > 0:
        tokens_len.append(curr)

    return np.array(tokens_len, dtype=np.int64)


def score_ngram(doc, model, tokenizer=None, n=3):
    """
    O que faz: Calcula a probabilidade de cada n-grama do documento usando um modelo estatístico de n-gramas, retornando um vetor de scores de fluência linguística.
    Por que faz: Fornece medidas de probabilidade de n-gramas usadas como características para distinguir textos humanos de gerados por IA.
    """
    if isinstance(doc, (list, tuple, np.ndarray)):
        tokens = doc
    elif callable(tokenizer):
        tokens = tokenizer(doc.strip())
    elif tokenizer is not None and hasattr(tokenizer, "encode"):
        tokens = tokenizer.encode(doc.strip(), add_special_tokens=False)
    else:
        tokens = doc

    if isinstance(tokens, dict) and "input_ids" in tokens:
        tokens = tokens["input_ids"]

    num_tokens = len(tokens)
    if num_tokens == 0 or n <= 0:
        return np.array([0.0], dtype=np.float64)

    if n == 1:
        scores = (model.n_gram_probability((t,)) for t in tokens)
    else:
        token_list = tokens if isinstance(tokens, list) else list(tokens)
        padded = [0] * (n - 1) + token_list
        windows = zip(*(padded[i:] for i in range(n)))
        scores = (model.n_gram_probability(ngram) for ngram in windows)

    return np.fromiter(scores, dtype=np.float64, count=num_tokens)


def normalize(data, mu=None, sigma=None, ret_mu_sigma=False):
    """
    O que faz: Normaliza uma matriz de dados aplicando (x - mu) / sigma, com proteção contra desvio padrão zero.
    Por que faz: Padroniza as características para o classificador, evitando divisão por zero em colunas constantes.
    """
    arr = np.asarray(data, dtype=np.float64)
    if mu is None:
        mu = np.mean(arr, axis=0)
    if sigma is None:
        sigma = np.std(arr, axis=0)
    safe_sigma = np.where(sigma != 0, sigma, 1.0)
    result = (arr - mu) / safe_sigma
    return (result, mu, safe_sigma) if ret_mu_sigma else result


def convert_file_to_logprob_file(file_name, model):
    """
    O que faz: Constrói o caminho do arquivo de logprobs associado a um texto e modelo específico.
    Por que faz: Permite localizar os arquivos de probabilidade pré-calculados no disco de forma padronizada.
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
    O que faz: Calcula as características manuais de classificação a partir do vetor de log-probabilidade do Sabiá.
    Por que faz: Fornece características baseadas em surpresa do modelo de linguagem para o classificador. O parâmetro llama3_logprobs é mantido na assinatura por retrocompatibilidade.
    """
    sabia = np.asarray(sabia_logprobs, dtype=np.float64)

    outliers = sabia[sabia > 3]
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

    # Placeholders mantidos para preservar o vetor de 7 features (legado LLaMA-3)
    X.append(0.0)
    X.append(0.0)

    token_lens = np.asarray(get_token_len(tokens), dtype=np.float64)
    mean_len_top, mean_len_bot = _mean_top_bottom(token_lens)
    X.append(mean_len_top)
    X.append(mean_len_bot)

    return X


def t_featurize(file, num_tokens=768):
    """
    O que faz: Lê os arquivos extraídos no disco e constrói o vetor de características base padronizado para um documento, usando apenas os dados do Sabiá.
    Por que faz: Fornece o vetor de características padrão para um documento, utilizando leitura de passagem única para máxima eficiência de E/S.
    """
    sabia_file = convert_file_to_logprob_file(file, "sabia")
    sabia_logprobs, tokens = get_logprobs_and_tokens(sabia_file, max_tokens=num_tokens)
    llama_dummy = np.zeros(len(tokens), dtype=np.float64)
    return t_featurize_logprobs(llama_dummy, sabia_logprobs, tokens)


def select_features(exp_to_data, labels, verbose=True, to_normalize=True, indices=None):
    """
    O que faz: Seleciona iterativamente as melhores características simbólicas por forward selection usando validação cruzada aninhada (nested CV).
    Por que faz: Escolhe as características mais relevantes para o classificador, evitando vazamento de dados (data leakage) entre a seleção de features e a estimativa de desempenho.
    """
    if to_normalize:
        normalized_exp_to_data = {key: normalize(val) for key, val in exp_to_data.items()}
    else:
        normalized_exp_to_data = exp_to_data

    def get_data(*exp):
        return np.concatenate([normalized_exp_to_data[e] for e in exp], axis=1)

    val_exp = list(exp_to_data.keys())
    curr = -np.inf
    best_features = []
    i = 0

    while val_exp:
        best_score, best_exp = -np.inf, ""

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

        if not best_exp or best_score <= curr:
            break
        best_features.append(best_exp)
        val_exp.remove(best_exp)
        curr = best_score
        i += 1

    return best_features


def compute_text_hash(text: str) -> str:
    """
    O que faz: Calcula um hash SHA-256 do conteúdo do texto.
    Por que faz: Permite detectar se um arquivo de logprobs está desatualizado em relação ao texto de origem.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def verify_logprob_freshness(
    logprob_file: str, source_text: str, model_name: str, max_tokens: int = None
) -> bool:
    """Verifica se o arquivo de logprobs existe e corresponde ao texto, modelo e limite de tokens."""
    hash_file = logprob_file + ".hash"
    if not os.path.exists(logprob_file) or not os.path.exists(hash_file):
        return False

    current_hash = compute_text_hash(source_text)
    try:
        with open(hash_file, "r", encoding="utf-8") as f:
            stored = f.read().strip()
        expected = (
            f"{current_hash}|{model_name}|{max_tokens}"
            if max_tokens is not None
            else f"{current_hash}|{model_name}"
        )
        return stored == expected
    except OSError:
        return False


def save_logprob_freshness(
    logprob_file: str, source_text: str, model_name: str, max_tokens: int = None
):
    """Salva o hash do texto, o nome do modelo e max_tokens no arquivo sidecar .hash."""
    current_hash = compute_text_hash(source_text)
    hash_file = logprob_file + ".hash"
    out_dir = os.path.dirname(hash_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    payload = (
        f"{current_hash}|{model_name}|{max_tokens}"
        if max_tokens is not None
        else f"{current_hash}|{model_name}"
    )
    with open(hash_file, "w", encoding="utf-8") as f:
        f.write(payload)