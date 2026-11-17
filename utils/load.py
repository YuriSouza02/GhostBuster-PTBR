"""
Modificações:
1. Adição da verificação 'endswith(".txt")' para evitar o carregamento de arquivos indesejados (ex: .DS_Store).
2. Adição de 'sorted(os.listdir(path))' no carregamento normal para garantir consistência dos splits em diferentes sistemas operacionais.
3. Tradução das documentações (docstrings) para o português.
4. Adição das constantes IA_FOLDER_NAMES e HUMAN_FOLDER_NAMES para reconhecer pastas de IA e humanas.
5. Adição da função label_from_path(file_path) que extrai o rótulo (0 = humano, 1 = IA, -1 = indeterminado) a partir do caminho do arquivo, suportando nomes de pasta 'human', 'ia', 'ai' e 'IA' (case-insensitive).
"""

import csv
import json
import os
import re
from dataclasses import dataclass

import numpy as np
import tqdm


# Diretórios internos que não contêm os textos principais e devem ser ignorados na varredura
DIR_IGNORE = {"logprobs", "prompts", "headlines"}

# Nomes de pastas que indicam textos gerados por IA (positivos)
IA_FOLDER_NAMES = {"ia", "ai"}

# Nomes de pastas que indicam textos humanos (negativos)
HUMAN_FOLDER_NAMES = {"human"}


def label_from_path(file_path: str) -> int:
    """
    Extrai o rótulo (0 = humano, 1 = IA, -1 = indeterminado) a partir do caminho do arquivo.
    Avalia os componentes de diretório e nome de arquivo isoladamente para evitar falsos-positivos
    com substrings (ex: 'diario', 'avaliacao', 'noticia' não devem ser marcados como IA).
    """
    path_parts = [p.lower() for p in os.path.normpath(file_path).split(os.sep)]

    # 1. Checa das pastas mais próximas (imediatamente superiores) até a raiz
    for part in reversed(path_parts[:-1]):
        subparts = set(re.split(r"[_.-]", part))
        if any(name in subparts or name == part for name in IA_FOLDER_NAMES):
            return 1
        if any(name in subparts or name == part for name in HUMAN_FOLDER_NAMES):
            return 0

    # 2. Se não encontrou nas pastas, verifica os tokens do nome do arquivo
    filename = os.path.splitext(path_parts[-1])[0]
    file_subparts = set(re.split(r"[_.-]", filename))
    if any(name in file_subparts or name == filename for name in IA_FOLDER_NAMES):
        return 1
    if any(name in file_subparts or name == filename for name in HUMAN_FOLDER_NAMES):
        return 0

    return -1


@dataclass
class Dataset:
    """
    Representação estruturada de um conjunto de dados, definindo seu tipo ('normal' ou 'author') e seu caminho no disco.
    """
    type: str
    path: str


def get_generate_dataset_normal(path: str, verbose=False):
    """
    Lê e retorna a lista de caminhos de arquivos de texto de um diretório plano (sem subpastas de classificação).
    """
    if not os.path.isdir(path):
        return []
    files = []
    # sorted() adicionado para garantir ordem determinística entre sistemas operacionais
    arquivos_ordenados = sorted(os.listdir(path))
    to_iter = tqdm.tqdm(arquivos_ordenados) if verbose else arquivos_ordenados

    for file in to_iter:
        # Ignora diretórios listados e força a leitura apenas de arquivos de texto
        if file in DIR_IGNORE or not file.endswith(".txt"):
            continue
        files.append(f"{path}/{file}")

    return files


def get_generate_dataset_author(path: str, author: str = None, verbose=False):
    """
    Lê e retorna a lista de caminhos de arquivos de texto de um diretório organizado por subpastas (ex: por autor ou modelo de IA).
    """
    if not os.path.isdir(path):
        return []

    files = []

    if author is None:
        authors = sorted(os.listdir(path))
    else:
        authors = [author]

    to_iter = tqdm.tqdm(authors) if verbose else authors

    for author_name in to_iter:
        author_path = f"{path}/{author_name}"
        if not os.path.isdir(author_path):
            continue
            
        for file in sorted(os.listdir(author_path)):
            if file in DIR_IGNORE or not file.endswith(".txt"):
                continue
            files.append(f"{path}/{author_name}/{file}")

    return files


def get_generate_dataset(*datasets: Dataset):
    """
    Retorna uma função (closure) que aplica a função de featurização (ex: t_featurize) 
    sobre os arquivos dos datasets especificados, retornando uma matriz NumPy final.
    """
    def generate_dataset(featurize, split=None, verbose=False, author=None):
        files = []
        for dataset in datasets:
            if dataset.type == "normal":
                files += get_generate_dataset_normal(dataset.path, verbose=False)
            elif dataset.type == "author":
                files += get_generate_dataset_author(dataset.path, author=author, verbose=False)

        # Se um índice de separação (split) for passado, recorta apenas os arquivos pertinentes
        if split is not None:
            files = np.array(files)[split]

        data = []
        files_iter = tqdm.tqdm(files, desc="Featurizando dados") if verbose else files

        for file in files_iter:
            # Dupla checagem para evitar varrer arquivos de logprobs no lugar dos textos originais
            if "logprobs" in file:
                continue
            data.append(featurize(file))
            
        return np.array(data)

    return generate_dataset


def load_labels_from_file(labels_path: str) -> dict:
    """
    Carrega rótulos de um arquivo CSV ou JSON contendo mapeamento de caminho do arquivo para rótulo.
    CSV esperado: duas colunas (file_path,label) com cabeçalho.
    JSON esperado: dicionário {file_path: label}.
    Retorna um dicionário {file_path: int_label}.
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
            for row in reader:
                labels[row["file_path"]] = int(row["label"])
    else:
        raise ValueError(
            f"Formato de rótulos não suportado: {ext}. Use .csv ou .json."
        )

    return labels


def save_labels_to_file(labels_path: str, labels_dict: dict):
    """
    Salva um dicionário {file_path: int_label} em arquivo CSV ou JSON.
    O formato é inferido pela extensão do caminho (.csv ou .json).
    """
    ext = os.path.splitext(labels_path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(labels_path)), exist_ok=True)

    if ext == ".json":
        with open(labels_path, "w", encoding="utf-8") as f:
            json.dump(labels_dict, f, ensure_ascii=False, indent=2)
    elif ext == ".csv":
        with open(labels_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["file_path", "label"])
            for file_path, label in labels_dict.items():
                writer.writerow([file_path, label])
    else:
        raise ValueError(
            f"Formato de rótulos não suportado: {ext}. Use .csv ou .json."
        )


def labels_from_path_or_file(
    files: list, labels_file: str = None, fallback_fn=label_from_path
) -> list:
    """
    Retorna a lista de rótulos para os arquivos fornecidos.
    Se labels_file for fornecido, carrega os rótulos desse arquivo (CSV/JSON).
    Caso contrário, usa a função de fallback (label_from_path) para inferir
    os rótulos a partir do caminho dos arquivos.
    """
    if labels_file:
        labels_map = load_labels_from_file(labels_file)
        return [labels_map.get(f, -1) for f in files]
    return [fallback_fn(f) for f in files]