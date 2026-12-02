"""
Diretório: utils | Arquivo: load.py
Propósito: Fornece utilitários de carregamento de dados, incluindo extração de rótulos por caminho de arquivo, leitura de datasets, cache do tokenizador BERTimbau e do modelo de trigramas, e carregamento de features selecionadas.
"""

import csv
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import tqdm


DIR_IGNORE = {"logprobs", "prompts", "headlines"}

IA_FOLDER_NAMES = {"ia", "ai"}

HUMAN_FOLDER_NAMES = {"human"}


def _has_ignored_dir(file_path: str) -> bool:
    """Verifica se algum diretório do caminho pertence a DIR_IGNORE."""
    parts = os.path.normpath(file_path).split(os.sep)[:-1]
    return any(part in DIR_IGNORE for part in parts)


def label_from_path(file_path: str) -> int:
    """
    O que faz: Extrai o rótulo (0 = humano, 1 = IA, -1 = indeterminado) a partir do caminho do arquivo.
    Por que faz: Permite rotular automaticamente os textos com base na estrutura de pastas, evitando rótulos manuais.
    """
    path_parts = [p.lower() for p in os.path.normpath(file_path).split(os.sep)]

    # 1. Checa das pastas mais próximas (imediatamente superiores) até a raiz
    for part in reversed(path_parts[:-1]):
        subparts = set(re.split(r"[_\-.\s]+", part))
        if any(name in subparts or name == part for name in IA_FOLDER_NAMES):
            return 1
        if any(name in subparts or name == part for name in HUMAN_FOLDER_NAMES):
            return 0

    # 2. Se não encontrou nas pastas, verifica os tokens do nome do arquivo
    filename = os.path.splitext(path_parts[-1])[0]
    file_subparts = set(re.split(r"[_\-.\s]+", filename))
    if any(name in file_subparts or name == filename for name in IA_FOLDER_NAMES):
        return 1
    if any(name in file_subparts or name == filename for name in HUMAN_FOLDER_NAMES):
        return 0

    return -1


@dataclass
class Dataset:
    """
    O que faz: Representa estruturalmente um conjunto de dados, definindo seu tipo e caminho no disco.
    Por que faz: Agrupa informações de tipo e caminho de um dataset para uso nas funções de geração de dados.
    """
    type: str
    path: str


def get_generate_dataset_normal(path: str, verbose=False):
    """
    O que faz: Lê e retorna a lista de caminhos de arquivos de texto de um diretório plano (sem subpastas de classificação).
    Por que faz: Fornece a lista de arquivos de texto brutos para processamento posterior no pipeline.
    """
    if not os.path.isdir(path):
        return []

    files = []
    arquivos_ordenados = sorted(os.listdir(path))
    to_iter = tqdm.tqdm(arquivos_ordenados) if verbose else arquivos_ordenados

    for file in to_iter:
        if file in DIR_IGNORE or not file.endswith(".txt"):
            continue
        full_path = os.path.join(path, file)
        if os.path.isfile(full_path):
            files.append(full_path)

    return files


def get_generate_dataset_author(path: str, author: str = None, verbose=False):
    """
    O que faz: Lê e retorna a lista de caminhos de arquivos de texto de um diretório organizado por subpastas (ex: por autor ou modelo de IA).
    Por que faz: Suporta datasets organizados em subpastas, permitindo carregar textos de autores ou modelos específicos.
    """
    if not os.path.isdir(path):
        return []

    files = []
    authors = sorted(os.listdir(path)) if author is None else [author]
    to_iter = tqdm.tqdm(authors) if verbose else authors

    for author_name in to_iter:
        if author_name in DIR_IGNORE:
            continue
        author_path = os.path.join(path, author_name)
        if not os.path.isdir(author_path):
            continue

        for file in sorted(os.listdir(author_path)):
            if file in DIR_IGNORE or not file.endswith(".txt"):
                continue
            full_path = os.path.join(author_path, file)
            if os.path.isfile(full_path):
                files.append(full_path)

    return files


def get_generate_dataset(*datasets: Dataset):
    """
    O que faz: Retorna uma função (closure) que aplica uma função de featurização sobre os arquivos dos datasets especificados, retornando uma matriz NumPy final.
    Por que faz: Fornece uma interface unificada para gerar dados featurizados a partir de múltiplos datasets.
    """
    def generate_dataset(featurize, split=None, verbose=False, author=None):
        files = []
        for dataset in datasets:
            if dataset.type == "normal":
                files += get_generate_dataset_normal(dataset.path, verbose=False)
            elif dataset.type == "author":
                files += get_generate_dataset_author(dataset.path, author=author, verbose=False)
            else:
                raise ValueError(
                    f"Tipo de dataset não suportado: '{dataset.type}'. Use 'normal' ou 'author'."
                )

        files = [f for f in files if not _has_ignored_dir(f)]

        if split is not None:
            files = np.array(files)[split]

        data = []
        files_iter = tqdm.tqdm(files, desc="Featurizando dados") if verbose else files

        for file in files_iter:
            data.append(featurize(file))

        return np.array(data)

    return generate_dataset


def load_labels_from_file(labels_path: str) -> dict:
    """
    O que faz: Carrega rótulos de um arquivo CSV ou JSON contendo mapeamento de caminho do arquivo para rótulo.
    Por que faz: Permite usar rótulos personalizados fornecidos externamente em vez de inferir pelo caminho.
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Arquivo de rótulos não encontrado: {labels_path}")

    labels = {}
    ext = os.path.splitext(labels_path)[1].lower()

    if ext == ".json":
        with open(labels_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for file_path, label in raw.items():
            labels[file_path] = int(label)
    elif ext == ".csv":
        with open(labels_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or not {"file_path", "label"}.issubset(reader.fieldnames):
                raise ValueError(
                    "O arquivo CSV de rótulos deve conter as colunas 'file_path' e 'label'."
                )
            for row in reader:
                labels[row["file_path"]] = int(row["label"])
    else:
        raise ValueError(
            f"Formato de rótulos não suportado: {ext}. Use .csv ou .json."
        )

    return labels


def labels_from_path_or_file(
    files: list, labels_file: str = None, fallback_fn=label_from_path
) -> list:
    """
    O que faz: Retorna a lista de rótulos para os arquivos fornecidos, usando um arquivo de rótulos ou uma função de fallback.
    Por que faz: Suporta tanto rótulos explícitos via arquivo quanto inferência automática pelo caminho do arquivo.
    """
    if labels_file:
        labels_map = load_labels_from_file(labels_file)
        norm_map = {os.path.normpath(k): v for k, v in labels_map.items()}
        return [
            labels_map.get(f, norm_map.get(os.path.normpath(f), -1))
            for f in files
        ]
    return [fallback_fn(f) for f in files]


def read_text_file(file_path: str, strip: bool = True) -> str:
    """
    O que faz: Lê o conteúdo de um arquivo de texto de forma segura, garantindo fechamento imediato do descritor.
    Por que faz: Fornece uma função centralizada e reutilizável para leitura de textos de entrada no pipeline.
    """
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    return content.strip() if strip else content


DEFAULT_BEST_FEATURES = [
    "sabia-logprobs v-div unigram-logprobs v-> trigram-logprobs s-avg",
    "trigram-logprobs v-sub sabia-logprobs s-avg",
    "trigram-logprobs v-div sabia-logprobs s-avg-top-25",
    "sabia-logprobs v-div unigram-logprobs v-< trigram-logprobs s-avg",
]

DEFAULT_FEATURE_CANDIDATE_PATHS = [
    "model/features.txt",
    "results/best_features_four.txt",
    "results/best_features.txt",
    "results/best_features_three.txt",
]


def load_best_features(
    candidates: list = None, fallback: list = None, verbose: bool = False
) -> list:
    """
    O que faz: Carrega a lista de características simbólicas selecionadas a partir do primeiro arquivo existente na lista de candidatos.
    Por que faz: Unifica a lógica de carregamento de features que antes se repetia em classify.py, train.py e run.py.
    """
    if candidates is None:
        candidates = DEFAULT_FEATURE_CANDIDATE_PATHS
    if fallback is None:
        fallback = DEFAULT_BEST_FEATURES

    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                features = [line.strip() for line in f if line.strip()]
            if features:
                if verbose:
                    print(f"Usando features salvas de {path}: {len(features)} features")
                return features

    return list(fallback)


_trigram_model_cache = {}


def load_trigram_model(model_path: str = "model/trigram_model_pt.pkl"):
    """
    O que faz: Carrega o modelo de trigramas com cache em memória indexado por caminho, evitando re-leituras em chamadas consecutivas.
    Por que faz: Garante que cada modelo de trigramas seja carregado apenas uma vez e reutilizado em todo o pipeline.
    """
    abs_path = os.path.abspath(model_path)
    if abs_path in _trigram_model_cache:
        return _trigram_model_cache[abs_path]

    if os.path.exists(abs_path):
        import joblib

        model = joblib.load(abs_path)
        _trigram_model_cache[abs_path] = model
        return model
    return None


_bert_tokenizer_cache = None


def get_bert_tokenizer():
    """
    O que faz: Carrega o tokenizador BERTimbau de forma preguiçosa (lazy loading) e com cache em memória.
    Por que faz: Evita imports pesados e downloads redundantes do tokenizador, reutilizando a instância em memória.
    """
    global _bert_tokenizer_cache
    if _bert_tokenizer_cache is None:
        from transformers import AutoTokenizer

        try:
            _bert_tokenizer_cache = AutoTokenizer.from_pretrained(
                "neuralmind/bert-base-portuguese-cased",
                local_files_only=True,
            )
        except OSError:
            _bert_tokenizer_cache = AutoTokenizer.from_pretrained(
                "neuralmind/bert-base-portuguese-cased"
            )
    return _bert_tokenizer_cache