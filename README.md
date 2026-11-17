Como rodar: 

Dado os LogProbs do modelo já calculado e posto na pasta /model, e os logProbs do LLama3 e o Sabiá ja calculados e postos nas pastas data/human/LogProbs e data/IA/LogProbs. Rodar:

- Python setup.py
- python train.py --perform_feature_selection

Para gerar as features que serão usadas no clasificador. Apos isso rodar:

python classify.py --file "caminho do arquivo com o texto"

Ps.: todo texto dentro do projeto precisa estar em txt.