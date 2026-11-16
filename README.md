descrição da finalidade de cada um dos scripts principais.

1. generate.py
Motor de criação do seu conjunto de dados (dataset). Ele cuida de três frentes: padroniza os textos humanos originais, usa a API da OpenAI para gerar respostas sintéticas a partir de prompts, e aplica técnicas de Data Augmentation. Se no futuro você precisar adicionar uma nova base de textos humanos, sera feito aqui.

Alterações Realizadas (Refatoração):
- Unificação de Datasets: Remoção das divisões complexas por domínio (wp, reuter, essay) para um fluxo unificado (data/textos/human e data/textos/ai).
- Tradução de Prompts: precisa ver isso aqui*****
- Nacionalização do WordNet: Chamada wordnet.synsets configurada com a flag lang='por' para buscar sinônimos corretos no idioma.
- Novo Modelo de Paráfrase: Substituição do modelo Pegasus (inglês) pelo PTT5 (treinado na Unicamp) para alterações em nível de sentença.

2. llama.py
Este script extrai as características (Feature Engineering). É descobrir quais fórmulas matemáticas (operações em vetores e escalares) separam melhor humanos de máquinas. Ele cruza os dados probabilísticos dos modelos base (LLaMA-3, Sabiá, Trigramas) gerando milhares de combinações simbólicas para encontrar as best_features. Se no futuro você queira usar um novo modelo de avaliação (como um futuro "GPT-5 Local") para extrair as probabilidades, você vai adicionar as chamadas aqui.

Alterações Realizadas (Refatoração):
- Tokenização Adequada: Troca do corpus Brown e do tokenizador do LLaMA-2 pelo AutoTokenizer do BERTimbau (neuralmind/bert-base-portuguese-cased).
- Simplificação Estrutural: Adaptação para ler apenas das duas pastas padronizadas (human e ai).
- Rótulos Dinâmicos: A identificação de qual texto é IA passou a ser feita inspecionando a string do caminho do arquivo.
- Atualização de Modelos Base: Inserção do LLaMA-3 e do Sabiá no mapeamento de vetores (vector_map), aposentando os modelos ada e davinci.

3. train.py
O train.py consolida os dados matemáticos gerados pelas etapas anteriores, normaliza esses valores (aplicando média e desvio padrão para evitar distorções estatísticas) e treina o modelo de Regressão Logística. Ao final, ele empacota e salva a inteligência na pasta model/. Se você quiser trocar o algoritmo de classificação ou alterar a forma de validação, deverá ser feito aqui.

Alterações Realizadas (Refatoração):
- Enclausuramento de Execução: Variáveis globais soltas e aberturas de arquivo (como a leitura do .txt de features) foram movidas para dentro de blocos seguros para evitar erros de compilação.
- Tokenizador PT-BR: Adoção do BERTimbau em substituição ao tiktoken.
- Unificação de Fluxo: Compatibilização com a estrutura única de IA vs. Humano.

1. run.py
O run.py coloca o modelo à prova. Ele avalia baselines (como treinar uma rede neural pura para comparar com a regressão logística), faz busca por hiperparâmetros (GridSearch) e mede o Erro Esperado de Calibração (ECE). Se você quiser gerar gráficos para um artigo científico, provar que o seu modelo é melhor que um modelo gringo, ou analisar o impacto (F1-score) que a quantidade de textos de treino tem na acurácia, deverá ser feito aqui.

Alterações Realizadas (Refatoração):
- Remoção de Domínios Complexos: Limpeza de todas as lógicas que faziam comparações cruzadas entre domínios que não existem mais no seu projeto (como wp contra essay).
- Baseline Nacionalizado: O modelo de comparação (baseline), que antes era o RoBERTa em inglês, foi substituído pelo carregamento nativo do BERTimbau via Hugging Face.
- Limpeza de Datasets Legados: Remoção de flags e chamadas para datasets gringos que estavam poluindo o código, como testes no TOEFL e lang8.
- Matriz de Logprobs: Atualização das chamadas de avaliação para esperar vetores dos modelos LLaMA-3 e Sabiá.

1. classify.py
Este arquivo que será chamado na prática quando um usuário enviar um texto para ser analisado. Ele é projetado para ser leve, rápido e não depender de treinos demorados. Ele lê um arquivo de texto qualquer fornecido via terminal, aplica a exata mesma régua estatística e simbólica descoberta no treinamento, e retorna a probabilidade final (0% a 100%) daquele texto ser sintético.

Alterações Realizadas (Refatoração):
- Independência de Nuvem: Remoção completa da biblioteca da OpenAI e das chaves de API. O modelo agora é projetado para inferência 100% local.
- Tokenização Homogênea: Padronização com o tokenizador do BERTimbau.
- Trigrama Estático (Otimização): Em vez de tentar "aprender" o idioma calculando o modelo de n-gramas em tempo de execução para cada requisição, ele agora carrega instantaneamente o arquivo .pkl estático pré-treinado em português.
- Limpeza de Encoding: Remoção do dicionário de substituição de subwords legados do GPT-2, que poderiam corromper os tokens do modelo em português atual.