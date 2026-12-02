"""
Diretório: utils | Arquivo: symbolic.py
Propósito: Gera características simbólicas e vetores de log-probabilidade para o GhostBuster-PTBR, definindo operações vetoriais e escalares usadas na força bruta de combinações de features e funções para carregar logprobs.
"""

from collections import defaultdict
import os

import joblib
import numpy as np
import tqdm

from utils.featurize import (
    convert_file_to_logprob_file,
    get_logprobs,
    score_ngram,
)
from utils.load import (
    DIR_IGNORE,
    get_bert_tokenizer,
    load_trigram_model,
    read_text_file,
)
from utils.n_gram import TrigramBackoff


def _align_vectors(a, b):
    """
    O que faz: Alinha dois vetores de logprobs truncando-os pelo menor comprimento comum.
    Por que faz: Cada modelo de linguagem (Sabiá, BERTimbau) usa um tokenizador diferente, então os vetores precisam ser alinhados antes de operações elementares.
    """
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    min_len = min(len(a), len(b))
    return a[:min_len], b[:min_len]


def _v_div(a, b):
    """
    O que faz: Realiza divisão elemento a elemento de dois vetores alinhados, tratando divisão por zero.
    Por que faz: Fornece a operação de divisão vetorial segura para uso nas expressões simbólicas.
    """
    x, y = _align_vectors(a, b)
    return np.divide(x, y, out=np.zeros_like(x), where=(y != 0))


vec_functions = {
    "v-add": lambda a, b: np.add(*_align_vectors(a, b)),
    "v-sub": lambda a, b: np.subtract(*_align_vectors(a, b)),
    "v-mul": lambda a, b: np.multiply(*_align_vectors(a, b)),
    "v-div": _v_div,
    "v->": lambda a, b: np.greater(*_align_vectors(a, b)).astype(float),
    "v-<": lambda a, b: np.less(*_align_vectors(a, b)).astype(float),
}

COMMUTATIVE_VEC_FUNCS = {"v-add", "v-mul"}
NON_COMMUTATIVE_VEC_FUNCS = {"v-sub", "v-div", "v->", "v-<"}

scalar_functions = {
    "s-max": lambda x: float(np.max(x)) if len(x) > 0 else 0.0,
    "s-min": lambda x: float(np.min(x)) if len(x) > 0 else 0.0,
    "s-avg": lambda x: float(np.mean(x)) if len(x) > 0 else 0.0,
    "s-avg-top-25": lambda x: (
        float(np.mean(np.sort(x)[::-1][:25])) if len(x) > 0 else 0.0
    ),
    "s-len": lambda x: float(len(x)),
    "s-var": lambda x: float(np.var(x)) if len(x) > 0 else 0.0,
    "s-l2": lambda x: float(np.linalg.norm(x)) if len(x) > 0 else 0.0,
}

vectors = ["sabia-logprobs", "trigram-logprobs", "unigram-logprobs"]

vec_combinations = defaultdict(list)
for i in range(len(vectors)):
    for j in range(i):
        for func in COMMUTATIVE_VEC_FUNCS:
            vec_combinations[vectors[i]].append(f"{func} {vectors[j]}")

for vec1 in vectors:
    for vec2 in vectors:
        if vec1 != vec2:
            for func in NON_COMMUTATIVE_VEC_FUNCS:
                vec_combinations[vec1].append(f"{func} {vec2}")


def get_words(exp):
    """
    O que faz: Divide uma expressão simbólica em palavras (tokens) separadas por espaço.
    Por que faz: Permite processar cada componente de uma expressão simbólica individualmente.
    """
    return exp.split()


def calc_symbolic_feature(file, exp, vector_map):
    """
    O que faz: Calcula o valor escalar de uma expressão simbólica para um arquivo, aplicando operações vetoriais e escalares sequencialmente.
    Por que faz: Avalia uma expressão simbólica composta (ex: "sabia-logprobs v-add trigram-logprobs s-avg") para gerar uma característica numérica.
    """
    exp_tokens = get_words(exp)
    if not exp_tokens:
        return 0.0

    first_val = vector_map[exp_tokens[0]]
    curr = first_val(file) if callable(first_val) else first_val

    i = 1
    while i < len(exp_tokens):
        token = exp_tokens[i]
        if token in vec_functions:
            if i + 1 >= len(exp_tokens):
                break
            next_val = vector_map[exp_tokens[i + 1]]
            next_vec = next_val(file) if callable(next_val) else next_val
            curr = vec_functions[token](curr, next_vec)
            i += 2
        elif token in scalar_functions:
            return scalar_functions[token](curr)
        else:
            i += 1
    return 0.0


def backtrack_functions(
    vectors=(
        "sabia-logprobs",
        "trigram-logprobs",
        "unigram-logprobs",
    ),
    max_depth=2,
):
    """
    O que faz: Constrói (backtrack) todas as possíveis features simbólicas até a profundidade máxima de operações vetoriais.
    Por que faz: Gera o espaço completo de combinações simbólicas para busca exaustiva das melhores características.
    """

    def helper(prev, depth):
        all_funcs = [f"{prev} {func}" for func in scalar_functions]

        if depth < max_depth:
            prev_word = get_words(prev)[-1]
            for comb in vec_combinations[prev_word]:
                all_funcs.extend(helper(f"{prev} {comb}", depth + 1))

        return all_funcs

    ret = []
    for vec in vectors:
        ret.extend(helper(vec, 0))
    return ret


def _get_bertimbau_tokenizer():
    """
    O que faz: Retorna uma função que tokeniza textos usando o tokenizador BERTimbau sem tokens especiais.
    Por que faz: Fornece uma interface simples de tokenização para uso nos modelos de n-gramas.
    """
    return lambda text: get_bert_tokenizer().encode(text, add_special_tokens=False)


def train_trigram(verbose=True, return_tokenizer=False):
    """
    O que faz: Treina e retorna um modelo trigrama utilizando o corpus MacMorpho em português.
    Por que faz: Gera o modelo de trigramas usado para calcular probabilidades de sequências de três tokens.
    """
    tokenizer = _get_bertimbau_tokenizer()

    import nltk

    try:
        from nltk.corpus import mac_morpho

        sentences = mac_morpho.sents()
    except LookupError:
        if verbose:
            print("Corpus 'mac_morpho' não encontrado. Baixando...")
        nltk.download("mac_morpho", quiet=not verbose)
        from nltk.corpus import mac_morpho

        sentences = mac_morpho.sents()

    if verbose:
        print("Tokenizando corpus...")
    tokenized_corpus = []
    sent_iter = tqdm.tqdm(sentences) if verbose else sentences
    for sentence in sent_iter:
        tokenized_corpus.extend(tokenizer(" ".join(sentence)))

    if verbose:
        print("\nTreinando modelo n-grama...")

    model = TrigramBackoff(tokenized_corpus)
    if return_tokenizer:
        return model, tokenizer
    return model


def get_all_logprobs(
    generate_dataset,
    preprocess=lambda x: x.strip(),
    verbose=True,
    trigram=None,
    tokenizer=None,
    num_tokens=2047,
):
    """
    O que faz: Extrai as logprobs do disco (apenas Sabiá) e as avaliações dos modelos estatísticos (trigramas e unigramas).
    Por que faz: Fornece os dados de log-probabilidade de todos os modelos necessários para a extração de características simbólicas.
    """
    if trigram is None:
        trigram = load_trigram_model()
        if trigram is None:
            trigram, tokenizer = train_trigram(verbose=verbose, return_tokenizer=True)
        elif tokenizer is None:
            tokenizer = _get_bertimbau_tokenizer()
    elif tokenizer is None:
        tokenizer = _get_bertimbau_tokenizer()

    llama3_logprobs, sabia_logprobs = {}, {}
    trigram_logprobs, unigram_logprobs = {}, {}

    if verbose:
        print("Carregando logprobs na memória...")

    file_names = generate_dataset(lambda file: file, verbose=False)
    to_iter = tqdm.tqdm(file_names) if verbose else file_names

    for file in to_iter:
        path_dirs = os.path.normpath(file).split(os.sep)[:-1]
        if any(d in DIR_IGNORE for d in path_dirs):
            continue

        doc = preprocess(read_text_file(file))
        doc_tokens = tokenizer(doc) if callable(tokenizer) else tokenizer.encode(doc, add_special_tokens=False)
        if isinstance(doc_tokens, dict) and "input_ids" in doc_tokens:
            doc_tokens = doc_tokens["input_ids"]
        doc_tokens = doc_tokens[:num_tokens]

        sabia_data = get_logprobs(
            convert_file_to_logprob_file(file, "sabia"),
            max_tokens=num_tokens,
        )

        sabia_logprobs[file] = sabia_data
        llama3_logprobs[file] = np.zeros(len(sabia_data), dtype=np.float64)
        trigram_logprobs[file] = score_ngram(doc_tokens, trigram, n=3)
        unigram_logprobs[file] = score_ngram(doc_tokens, trigram.base, n=1)

    return llama3_logprobs, sabia_logprobs, trigram_logprobs, unigram_logprobs


def generate_symbolic_data(
    generate_dataset,
    preprocess=lambda x: x,
    max_depth=2,
    output_file="symbolic_data",
    verbose=True,
    vector_map=None,
):
    """
    O que faz: Usa força bruta para gerar dados simbólicos combinados a partir das logprobs.
    Por que faz: Cria o dataset completo de características simbólicas para treinamento e seleção de features.
    """
    if vector_map is None:
        (
            llama3_logprobs,
            sabia_logprobs,
            trigram_logprobs,
            unigram_logprobs,
        ) = get_all_logprobs(generate_dataset, preprocess=preprocess, verbose=verbose)

        vector_map = {
            "llama3-logprobs": lambda file: llama3_logprobs[file],
            "sabia-logprobs": lambda file: sabia_logprobs[file],
            "trigram-logprobs": lambda file: trigram_logprobs[file],
            "unigram-logprobs": lambda file: unigram_logprobs[file],
        }

    all_funcs = backtrack_functions(max_depth=max_depth)

    if verbose:
        print(f"\nTotal de Features Encontradas: {len(all_funcs)}.")
        if all_funcs:
            sample_count = min(5, len(all_funcs))
            print(f"Amostrando {sample_count} features aleatórias:")
            for _ in range(sample_count):
                print(all_funcs[np.random.randint(0, len(all_funcs))])
        print("\nGerando base de dados simbólica...")

    file_list = generate_dataset(lambda file: file, verbose=False)
    exp_to_data = {}
    funcs_iter = tqdm.tqdm(all_funcs) if verbose else all_funcs

    for exp in funcs_iter:
        exp_to_data[exp] = np.array(
            [calc_symbolic_feature(file, exp, vector_map) for file in file_list],
            dtype=np.float64,
        ).reshape(-1, 1)

    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    joblib.dump(exp_to_data, output_file)
    return exp_to_data


def get_exp_featurize(best_features, vector_map):
    """
    O que faz: Cria a função final que aplicará apenas as melhores expressões matemáticas simbólicas ao documento.
    Por que faz: Fornece a função de extração de características usando apenas o subconjunto selecionado de features simbólicas.
    """
    def exp_featurize(file):
        return np.array(
            [calc_symbolic_feature(file, exp, vector_map) for exp in best_features],
            dtype=np.float64,
        )

    return exp_featurize