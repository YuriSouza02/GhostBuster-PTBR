"""
Modificações:
1. Criação e uso automático de ambiente virtual local ('.venv/' na raiz do projeto),
   garantindo que nenhuma dependência seja instalada no Python global do sistema.
2. Proteção contra execução recursiva dentro de subprocessos isolados de build (PEP 517).
3. Instalação automática das dependências do 'requirements.txt' e dos runtimes CUDA 12
   ('nvidia-cuda-runtime-cu12' e 'nvidia-cublas-cu12') via pip dentro do '.venv/'.
4. Download automático exclusivo do modelo quantizado GGUF ('TheBloke/sabia-7B-GGUF' -> 'sabia-7b.Q4_K_M.gguf', ~4.08 GB)
   e cache do Hugging Face dentro da pasta local 'Sabia/'.
"""

import os
import sys
import venv
import subprocess
from setuptools import setup, find_packages
from setuptools.command.install import install
from setuptools.command.develop import develop

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(BASE_DIR, ".venv")
REQUIREMENTS_PATH = os.path.join(BASE_DIR, "requirements.txt")
SABIA_DIR = os.path.join(BASE_DIR, "Sabia")

GGUF_REPO_ID = "TheBloke/sabia-7B-GGUF"
GGUF_FILENAME = "sabia-7b.Q4_K_M.gguf"
CUDA_RUNTIME_PKGS = [
    "nvidia-cuda-runtime-cu12",
    "nvidia-cublas-cu12",
]


def _em_subprocesso_build():
    """Retorna True se o setup.py estiver sendo executado internamente pelo pip/PEP 517."""
    if os.environ.get("GHOSTBUSTER_SETUP_RUNNING") == "1":
        return True
    if "pip-build-env" in os.environ.get("PYTHONPATH", ""):
        return True
    return False


def _get_venv_python():
    """Retorna o caminho do executável Python dentro do .venv local do projeto."""
    if os.name == "nt":
        return os.path.join(VENV_DIR, "Scripts", "python.exe")
    return os.path.join(VENV_DIR, "bin", "python")


def garantir_venv_local():
    """
    Garante que o setup.py seja executado pelo Python do ambiente virtual local (.venv/)
    dentro da pasta do projeto, criando-o caso ainda não exista.
    """
    if _em_subprocesso_build():
        return

    atual = os.path.normcase(os.path.abspath(sys.prefix))
    esperado = os.path.normcase(os.path.abspath(VENV_DIR))

    if atual == esperado:
        return

    venv_python = _get_venv_python()
    clean_env = os.environ.copy()
    clean_env.pop("PYTHONPATH", None)
    clean_env.pop("PYTHONHOME", None)

    if not os.path.exists(venv_python):
        print(f"Criando ambiente virtual local do projeto em '{VENV_DIR}'...")
        venv.create(VENV_DIR, with_pip=True)

    has_setuptools = subprocess.call(
        [venv_python, "-c", "import setuptools, wheel"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=clean_env,
    )
    if has_setuptools != 0:
        print("Preparando ferramentas base (pip, setuptools, wheel) no .venv local...")
        subprocess.check_call(
            [venv_python, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
            env=clean_env,
        )

    print(f"Redirecionando instalação para o ambiente local: {venv_python}")
    args = sys.argv[1:] if len(sys.argv) > 1 else ["develop"]
    subprocess.check_call([venv_python, os.path.abspath(__file__), *args], env=clean_env)
    sys.exit(0)


def read_requirements():
    """
    Lê o arquivo requirements.txt e retorna a lista de dependências válidas.
    """
    if not os.path.exists(REQUIREMENTS_PATH):
        return []

    requirements = []
    with open(REQUIREMENTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            requirements.append(line)
    return requirements


def instalar_requirements():
    """
    Instala explicitamente as dependências listadas em requirements.txt e os runtimes CUDA 12.
    """
    if _em_subprocesso_build():
        return

    env = os.environ.copy()
    env["GHOSTBUSTER_SETUP_RUNNING"] = "1"

    if os.path.exists(REQUIREMENTS_PATH):
        print(f"Instalando dependências localmente de {REQUIREMENTS_PATH}...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--prefer-binary", "-r", REQUIREMENTS_PATH],
            env=env,
        )
    else:
        print(f"Aviso: Arquivo '{REQUIREMENTS_PATH}' não encontrado.")

    if sys.platform != "darwin":
        print("Instalando runtimes CUDA 12 localmente (nvidia-cuda-runtime-cu12, nvidia-cublas-cu12)...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--prefer-binary", *CUDA_RUNTIME_PKGS],
            env=env,
        )


def baixar_modelo_gguf():
    """
    Baixa o arquivo quantizado GGUF restrito à pasta local.
    """
    if _em_subprocesso_build():
        return

    os.makedirs(SABIA_DIR, exist_ok=True)
    os.environ["HF_HOME"] = os.path.join(SABIA_DIR, ".hf_cache")
    destino_gguf = os.path.join(SABIA_DIR, GGUF_FILENAME)

    if os.path.exists(destino_gguf):
        print(f"Modelo GGUF já encontrado em '{destino_gguf}'. Pulando download.")
        return

    print(f"Baixando modelo quantizado '{GGUF_FILENAME}' de '{GGUF_REPO_ID}' (~4.08 GB)...")
    from huggingface_hub import hf_hub_download

    hf_hub_download(
        repo_id=GGUF_REPO_ID,
        filename=GGUF_FILENAME,
        local_dir=SABIA_DIR,
    )


class PostInstallCommand(install):
    def run(self):
        instalar_requirements()
        baixar_modelo_gguf()
        install.run(self)


class PostDevelopCommand(develop):
    def run(self):
        instalar_requirements()
        baixar_modelo_gguf()
        env = os.environ.copy()
        env["GHOSTBUSTER_SETUP_RUNNING"] = "1"
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", BASE_DIR],
            env=env,
        )


if __name__ == "__main__":
    garantir_venv_local()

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