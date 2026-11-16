"""
Modificações:
1. Adição da verificação 'endswith(".txt")' para evitar o carregamento de arquivos indesejados (ex: .DS_Store).
2. Adição de 'sorted(os.listdir(path))' no carregamento normal para garantir consistência dos splits em diferentes sistemas operacionais.
3. Tradução das documentações (docstrings) para o português.
4. Adição das constantes IA_FOLDER_NAMES e HUMAN_FOLDER_NAMES para reconhecer pastas de IA e humanas.
5. Adição da função label_from_path(file_path) que extrai o rótulo (0 = humano, 1 = IA, -1 = indeterminado) a partir do caminho do arquivo, suportando nomes de pasta 'human', 'ia', 'ai' e 'IA' (case-insensitive).
"""

from dataclasses import dataclass
import tqdm
import numpy as np
import os
import re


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