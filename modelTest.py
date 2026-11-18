"""
Diretório: . | Arquivo: ModelTest.py
Propósito: Percorrer automaticamente todos os arquivos de texto do diretório de testes e executar o pipeline de classificação (classify.py) em lote.
"""

import os
import glob
import subprocess
import time
import sys  # Importante: permite acessar o executável Python atual

def testar_arquivos_em_lote():
    """
    O que faz: Busca todos os arquivos '.txt' na pasta 'data/testes/', executa o comando de classificação para cada um e exibe os resultados no console.
    Por que faz: Automatiza a validação do modelo em múltiplos textos sem a necessidade de rodar o comando manualmente arquivo por arquivo.
    """
    pasta_testes = os.path.join("data", "testes")
    arquivos_txt = glob.glob(os.path.join(pasta_testes, "*.txt"))
    
    if not arquivos_txt:
        print(f"Nenhum arquivo .txt encontrado em: {pasta_testes}")
        return

    print(f"Iniciando teste em lote para {len(arquivos_txt)} arquivo(s)...\n")
    print("=" * 60)

    for arquivo in arquivos_txt:
        print(f"Processando arquivo: {arquivo}")
        inicio = time.time()
        
        # Correção: Usando sys.executable para garantir que usamos o Python do .venv
        comando = [
            sys.executable, "classify.py",
            "--file", arquivo,
            "--allow_local_llm"
        ]
        
        try:
            # Executa o script classify.py e captura a saída
            processo = subprocess.run(
                comando, 
                capture_output=True, 
                text=True, 
                check=True
            )
            
            # Filtra a saída para remover os avisos do transformers/llama.cpp (opcional)
            linhas_saida = processo.stdout.split("\n")
            for linha in linhas_saida:
                if "llama_new_context_with_model" not in linha and "[transformers]" not in linha:
                    print(linha)
                    
        except subprocess.CalledProcessError as e:
            print(f"Erro ao processar o arquivo '{arquivo}'.")
            print("Detalhes do erro:", e.stderr)
            
        tempo_decorrido = time.time() - inicio
        print(f"Tempo de execução: {tempo_decorrido:.2f} segundos")
        print("=" * 60)

if __name__ == "__main__":
    testar_arquivos_em_lote()