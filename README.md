INSTRUÇÕES DE EXECUÇÃO - GHOSTBUSTER-PTBR

Pré-requisitos (Arquivos pré-processados):
Certifique-se de que os seguintes itens já estão organizados no repositório antes de rodar o sistema:
- Os arquivos do modelo (trigramas, etc.) já calculados estão na pasta: /model
- Os logProbs do Sabiá já calculados estão nas pastas: data/human/LogProbs e data/IA/LogProbs
- Os resultados do treinamento prévio feito no Colab estão na pasta: /results

Como Rodar (Ambiente Windows):

1. Crie o ambiente virtual local forçando o uso do Python 3.11:
   py -3.11 -m venv .venv

2. Ative o ambiente virtual no terminal (PowerShell):
   .\.venv\Scripts\Activate.ps1

3. Execute o setup para instalar todas as dependências e baixar o GGUF isoladamente:
   py -3.11 setup.py

4. Execute o classificador apontando para o seu arquivo de texto:
   python classify.py --file "Local do arquivo".txt --allow_local_llm

Observação Importante:
- Todo texto a ser lido ou processado por este projeto precisa, obrigatoriamente, estar no formato .txt.