"""
Modificações:
1. Vetores base 'davinci-logprobs' e 'ada-logprobs' substituídos por 'llama3-logprobs' e 'sabia-logprobs'.
2. Remoção do tiktoken. A tokenização agora usa o HuggingFace Transformers (BERTimbau).
3. O corpus de treino dos N-Gramas foi alterado do 'brown' (Inglês) para o 'mac_morpho' (Português do Brasil).
4. Traduções de prints e docstrings.
5. Substituída importação wildcard 'from utils.featurize import *' por importações explícitas das funções utilizadas, evitando poluição de namespace e dependências implícitas.
6. Alinhamento automático de vetores de logprobs com tamanhos diferentes (tokenizadores distintos: LLaMA-3, Sabiá e BERTimbau) antes das operações vetoriais.
7. Carregamento automático de 'model/trigram_model_pt.pkl' quando disponível, evitando retreinar o n-grama do zero.
"""

import os
from nltk.util import ngrams
from nltk.tokenize import word_tokenize

import tqdm
import numpy as np
import dill as pickle

# Importação para usar o tokenizador do projeto
from transformers import AutoTokenizer

from utils.featurize import (
    get_logprobs,
    get_tokens,
    get_token_len,
    score_ngram,
    normalize,
    t_featurize,
    t_featurize_logprobs,
    select_features,
    convert_file_to_logprob_file,
)
from utils.n_gram import *

from collections import Counter, defaultdict
from sklearn.linear_model import LogisticRegression


def _align_vectors(a, b):
    """
    Alinha dois vetores de logprobs truncando-os pelo menor comprimento comum,
    pois cada modelo (LLaMA-3, Sabiá, BERTimbau) usa um tokenizador diferente.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return np.zeros(1, dtype=np.float64), np.zeros(1, dtype=np.float64)
    min_len = min(len(a), len(b))
    return a[:min_len], b[:min_len]


def _v_div(a, b):
    x, y = _align_vectors(a, b)
    return np.divide(x, y, out=np.zeros_like(x), where=(y != 0), casting="unsafe")


vec_functions = {
    "v-add": lambda a, b: np.add(*_align_vectors(a, b)),
    "v-sub": lambda a, b: np.subtract(*_align_vectors(a, b)),
    "v-mul": lambda a, b: np.multiply(*_align_vectors(a, b)),
    "v-div": _v_div,
    "v->": lambda a, b: np.greater(*_align_vectors(a, b)).astype(float),
    "v-<": lambda a, b: np.less(*_align_vectors(a, b)).astype(float),
}

scalar_functions = {
    "s-max": lambda x: float(np.max(x)) if len(x) > 0 else 0.0,
    "s-min": lambda x: float(np.min(x)) if len(x) > 0 else 0.0,
    "s-avg": lambda x: float(np.mean(x)) if len(x) > 0 else 0.0,
    "s-avg-top-25": lambda x: float(np.mean(np.sort(x)[::-1][:25])) if len(x) > 0 else 0.0,
    "s-len": lambda x: float(len(x)),
    "s-var": lambda x: float(np.var(x)) if len(x) > 0 else 0.0,
    "s-l2": lambda x: float(np.linalg.norm(x)) if len(x) > 0 else 0.0,
}

vectors = ["llama3-logprobs", "sabia-logprobs", "trigram-logprobs", "unigram-logprobs"]

# Prepara as combinações de vetores
vec_combinations = defaultdict(list)
for vec1 in range(len(vectors)):
    for vec2 in range(vec1):
        for func in vec_functions:
            if func != "v-div":
                vec_combinations[vectors[vec1]].append(f"{func} {vectors[vec2]}")

for vec1 in vectors:
    for vec2 in vectors:
        if vec1 != vec2:
            vec_combinations[vec1].append(f"v-div {vec2}")


def get_words(exp):
    """
    Divide a expressão em palavras para serem processadas individualmente.
    """
    return exp.split(" ")


def backtrack_functions(
    vectors=(
        "llama3-logprobs",
        "sabia-logprobs",
        "trigram-logprobs",
        "unigram-logprobs",
    ),
    max_depth=2,
):
    """
    Constrói (backtrack) todas as possíveis features simbólicas até a profundidade máxima.
    """

    def helper(prev, depth):
        if depth >= max_depth:
            return []

        all_funcs = []
        prev_word = get_words(prev)[-1]

        for func in scalar_functions:
            all_funcs.append(f"{prev} {func}")

        for comb in vec_combinations[prev_word]:
            all_funcs += helper(f"{prev} {comb}", depth + 1)

        return all_funcs

    ret = []
    for vec in vectors:
        ret += helper(vec, 0)
    return ret


def _get_bertimbau_tokenizer():
    tokenizer_model = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")
    return lambda text: tokenizer_model.encode(text, add_special_tokens=False)


def train_trigram(verbose=True, return_tokenizer=False):
    """
    Treina e retorna um modelo trigrama utilizando o corpus MacMorpho em português.
    """
    tokenizer = _get_bertimbau_tokenizer()

    # Usamos o corpus mac_morpho (PT-BR) para treinar o modelo n-grama
    import nltk
    try:
        from nltk.corpus import mac_morpho
        sentences = mac_morpho.sents()
    except LookupError:
        if verbose:
            print("Corpus 'mac_morpho' não encontrado. Baixando...")
        nltk.download("mac_morpho")
        from nltk.corpus import mac_morpho
        sentences = mac_morpho.sents()

    if verbose:
        print("Tokenizando corpus...")
    tokenized_corpus = []
    for sentence in tqdm.tqdm(sentences):
        tokens = tokenizer(" ".join(sentence))
        tokenized_corpus += tokens

    if verbose:
        print("\nTreinando modelo n-grama...")

    if return_tokenizer:
        return TrigramBackoff(tokenized_corpus), tokenizer
    else:
        return TrigramBackoff(tokenized_corpus)


def get_all_logprobs(
    generate_dataset,
    preprocess=lambda x: x.strip(),
    verbose=True,
    trigram=None,
    tokenizer=None,
    num_tokens=2047,
):
    """
    Extrai as logprobs do disco (Llama3 e Sabia) e as avaliações dos modelos estatísticos.
    """
    if trigram is None:
        trigram_path = "model/trigram_model_pt.pkl"
        if os.path.exists(trigram_path):
            if verbose:
                print(f"Carregando modelo trigrama salvo de {trigram_path}...")
            with open(trigram_path, "rb") as f:
                trigram = pickle.load(f)
            if tokenizer is None:
                tokenizer = _get_bertimbau_tokenizer()
        else:
            trigram, tokenizer = train_trigram(verbose=verbose, return_tokenizer=True)
    elif tokenizer is None:
        tokenizer = _get_bertimbau_tokenizer()

    llama3_logprobs, sabia_logprobs = {}, {}
    trigram_logprobs, unigram_logprobs = {}, {}

    if verbose:
        print("Carregando logprobs na memória...")

    file_names = generate_dataset(lambda file: file, verbose=False)
    to_iter = tqdm.tqdm(file_names) if verbose else file_names

    for file in to_iter:
        if "logprobs" in file:
            continue

        with open(file, "r", encoding="utf-8", errors="ignore") as f:
            doc = preprocess(f.read())

        llama3_logprobs[file] = get_logprobs(
            convert_file_to_logprob_file(file, "llama3")
        )[:num_tokens]
        sabia_logprobs[file] = get_logprobs(
            convert_file_to_logprob_file(file, "sabia")
        )[:num_tokens]
        trigram_logprobs[file] = score_ngram(doc, trigram, tokenizer, n=3)[:num_tokens]
        unigram_logprobs[file] = score_ngram(doc, trigram.base, tokenizer, n=1)[:num_tokens]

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
    Usa força bruta para gerar dados simbólicos combinados a partir das logprobs.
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
        print("Amostrando 5 features aleatórias:")
        for i in range(5):
            print(all_funcs[np.random.randint(0, len(all_funcs))])
        print("\nGerando base de dados simbólica...")

    def calc_features(file, exp):
        exp_tokens = get_words(exp)
        curr = vector_map[exp_tokens[0]](file)

        for i in range(1, len(exp_tokens)):
            if exp_tokens[i] in vec_functions:
                next_vec = vector_map[exp_tokens[i + 1]](file)
                curr = vec_functions[exp_tokens[i]](curr, next_vec)
            elif exp_tokens[i] in scalar_functions:
                return scalar_functions[exp_tokens[i]](curr)

    exp_to_data = {}
    for exp in tqdm.tqdm(all_funcs):
        exp_to_data[exp] = generate_dataset(
            lambda file: calc_features(file, exp)
        ).reshape(-1, 1)

    with open(output_file, "wb") as f:
        pickle.dump(exp_to_data, f)


def get_exp_featurize(best_features, vector_map):
    """
    Cria a função final que aplicará apenas as melhores expressões matemáticas ao documento.
    """
    def calc_features(file, exp):
        exp_tokens = get_words(exp)
        curr = vector_map[exp_tokens[0]](file)

        for i in range(1, len(exp_tokens)):
            if exp_tokens[i] in vec_functions:
                next_vec = vector_map[exp_tokens[i + 1]](file)
                curr = vec_functions[exp_tokens[i]](curr, next_vec)
            elif exp_tokens[i] in scalar_functions:
                return scalar_functions[exp_tokens[i]](curr)

    def exp_featurize(file):
        return np.array([calc_features(file, exp) for exp in best_features])

    return exp_featurize