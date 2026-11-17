"""
Pacote utilitário do GhostBuster-PTBR.

Expõe de forma explícita as funções públicas de cada submódulo, evitando importações
wildcard que poluem o namespace e tornam rastreável a origem de cada símbolo.

Nota: este pacote contém utilitários de engenharia de features, modelagem estatística
de n-gramas e extração de log-probabilidades. Script de geração de dados (generate.py,
utils/generate.py) foram removidos do pacote pois já não fazem parte do fluxo essencial.
"""

from .write_logprobs import write_logprobs, write_llama_logprobs
from .featurize import (
    get_logprobs,
    get_tokens,
    get_token_len,
    score_ngram,
    normalize,
    convert_file_to_logprob_file,
    t_featurize_logprobs,
    t_featurize,
    select_features,
)
from .n_gram import NGramModel, DiscountBackoffModel, KneserNeyBaseModel, TrigramBackoff
from .score import k_fold_score
from .symbolic import (
    vec_functions,
    scalar_functions,
    vectors,
    vec_combinations,
    get_words,
    backtrack_functions,
    _align_vectors,
    get_all_logprobs,
    get_exp_featurize,
    generate_symbolic_data,
)
from .load import (
    DIR_IGNORE,
    IA_FOLDER_NAMES,
    HUMAN_FOLDER_NAMES,
    label_from_path,
    Dataset,
    get_generate_dataset_normal,
    get_generate_dataset_author,
    get_generate_dataset,
)