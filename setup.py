"""
Modificações:
1. Adicionada a leitura dinâmica do 'requirements.txt' para preencher as dependências (install_requires).
2. Inclusão de metadados descritivos para contextualizar a versão nacionalizada do projeto.
3. Adição de documentação e comentários em português.
4. Adicionada a execução automática do 'utils/extrator.py' para converter arquivos .vert em .txt.
5. Configurado comando padrão ('develop') para permitir executar 'python setup.py' sem argumentos.
"""

import os
import sys
import subprocess
from setuptools import setup, find_packages, Command
from setuptools.command.install import install
from setuptools.command.develop import develop


def read_requirements():
    """
    Lê o arquivo requirements.txt para garantir que todas as dependências
    sejam instaladas automaticamente com o pacote.
    """
    if os.path.exists("requirements.txt"):
        with open("requirements.txt", "r", encoding="utf-8") as f:
            return [
                line.strip() for line in f if line.strip() and not line.startswith("#")
            ]
    return []


def executar_extrator():
    """
    Executa o script text/extrator.py utilizando o mesmo interpretador Python
    para extrair os textos do arquivo .vert para .txt se o arquivo brwac.vert existir.
    """
    extrator_path = os.path.join("text", "extrator.py")
    vert_path = os.path.join("text", "brwac.vert")
    if not os.path.exists(extrator_path):
        raise FileNotFoundError(f"Script não encontrado: {extrator_path}")

    if not os.path.exists(vert_path):
        print(f"Aviso: Arquivo de corpus '{vert_path}' não encontrado. Pulando extração automática.")
        return

    print(f"Executando {extrator_path} para extrair textos do arquivo .vert...")
    subprocess.run([sys.executable, "extrator.py"], cwd="text", check=True)
    print("Extração concluída com sucesso.")


class PostInstallCommand(install):
    """Executa a instalação padrão e roda o extrator em seguida."""

    def run(self):
        install.run(self)
        executar_extrator()


class PostDevelopCommand(develop):
    """Executa a instalação em modo editável e roda o extrator em seguida."""

    def run(self):
        develop.run(self)
        executar_extrator()


class ExtrairCommand(Command):
    """Comando isolado para rodar apenas a extração via setup.py."""

    description = (
        "Extrai os textos de um arquivo .vert para .txt usando utils/extrator.py"
    )
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        executar_extrator()


if len(sys.argv) == 1:
    sys.argv.append("develop")

setup(
    name="ghostbuster",
    version="1.0",
    description="Pipeline de detecção de textos gerados por IA focado na língua portuguesa.",
    packages=find_packages(),
    install_requires=read_requirements(),
    cmdclass={
        "install": PostInstallCommand,
        "develop": PostDevelopCommand,
        "extrair": ExtrairCommand,
    },
)
