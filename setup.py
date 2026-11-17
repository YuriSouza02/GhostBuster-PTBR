"""
Modificações:
1. Leitura dinâmica do 'requirements.txt' (relativo ao diretório do setup.py) para preencher 'install_requires'.
2. Instalação automática das dependências do 'requirements.txt' via pip durante 'install' e 'develop' (incluindo execução direta de 'python setup.py').
3. Remoção completa da execução automática e do comando isolado do 'extrator.py' (não gera mais textos humanos).
4. Mantido comando padrão ('develop') para permitir executar 'python setup.py' sem argumentos.
"""

import os
import sys
import subprocess
from setuptools import setup, find_packages
from setuptools.command.install import install
from setuptools.command.develop import develop

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REQUIREMENTS_PATH = os.path.join(BASE_DIR, "requirements.txt")


def read_requirements():
    """
    Lê o arquivo requirements.txt e retorna a lista de dependências válidas
    para o parâmetro install_requires do setuptools.
    """
    if not os.path.exists(REQUIREMENTS_PATH):
        return []

    requirements = []
    with open(REQUIREMENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            # Ignora linhas vazias, comentários e flags específicas do pip (ex.: -r, --extra-index-url)
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            requirements.append(line)
    return requirements


def instalar_requirements():
    """
    Instala explicitamente as dependências listadas em requirements.txt via pip.
    Garante a instalação mesmo ao executar 'python setup.py' diretamente
    e evita recursão caso requirements.txt referencie o próprio pacote.
    """
    if os.environ.get("GHOSTBUSTER_INSTALLING_REQS") == "1":
        return

    if not os.path.exists(REQUIREMENTS_PATH):
        print(f"Aviso: Arquivo '{REQUIREMENTS_PATH}' não encontrado. Pulando instalação de dependências.")
        return

    print(f"Instalando dependências de {REQUIREMENTS_PATH}...")
    env = os.environ.copy()
    env["GHOSTBUSTER_INSTALLING_REQS"] = "1"
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-r", REQUIREMENTS_PATH],
        env=env,
    )
    print("Dependências instaladas com sucesso.")


class PostInstallCommand(install):
    """Executa a instalação padrão e instala os pacotes de requirements.txt."""

    def run(self):
        instalar_requirements()
        install.run(self)


class PostDevelopCommand(develop):
    """Executa a instalação em modo editável e instala os pacotes de requirements.txt."""

    def run(self):
        instalar_requirements()
        develop.run(self)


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
    },
)