"""
Modificações:
1. Tamanho do vocabulário padrão alterado de 50257 (GPT-2) para 29794 (BERTimbau), alinhando a suavização estatística ao novo tokenizador.
2. Tradução das docstrings e comentários técnicos explicativos para o português.
"""

import tqdm
from collections import defaultdict, Counter


def _default_counter_factory():
    """Factory para defaultdict: retorna [contagem_total, Counter_de_continuacao]."""
    return [0, Counter()]


class NGramModel:
    """
    Um modelo n-grama estatístico, onde 'alpha' é o parâmetro de suavização de Laplace (Laplace smoothing).
    """

    def __init__(self, train_text, n=2, alpha=3e-3, vocab_size=None):
        self.n = n
        if vocab_size is None:
            # Assume o tokenizador do BERTimbau (neuralmind/bert-base-portuguese-cased)
            self.vocab_size = 29794

        self.smoothing = alpha
        self.smoothing_f = alpha * self.vocab_size

        self.c = defaultdict(_default_counter_factory)
        for i in tqdm.tqdm(range(len(train_text) - n), desc=f"Treinando {n}-gram"):
            n_gram = tuple(train_text[i:i + n])
            self.c[n_gram[:-1]][1][n_gram[-1]] += 1
            self.c[n_gram[:-1]][0] += 1
        self.n_size = len(self.c)

    def n_gram_probability(self, n_gram):
        """
        Retorna a probabilidade do n-grama especificado ocorrer, aplicando a suavização de Laplace.
        """
        assert len(n_gram) == self.n
        it = self.c[tuple(n_gram[:-1])]
        prob = (it[1][n_gram[-1]] + self.smoothing) / (it[0] + self.smoothing_f)
        return prob


class DiscountBackoffModel(NGramModel):
    """
    Um modelo n-grama com desconto (discounting) e recuo (backoff). 'delta' é o parâmetro de desconto.
    """

    def __init__(self, train_text, lower_order_model, n=2, delta=0.9):
        super().__init__(train_text, n=n)
        self.lower_order_model = lower_order_model
        self.discount = delta

    def n_gram_probability(self, n_gram):
        """
        Calcula a probabilidade do n-grama. Se o contexto não foi visto, recua (backoff) para o modelo de ordem inferior.
        """
        assert len(n_gram) == self.n
        it = self.c[tuple(n_gram[:-1])]

        if it[0] == 0:
            return self.lower_order_model.n_gram_probability(n_gram[1:])

        prob = self.discount * \
            (len(it[1]) / it[0]) * \
            self.lower_order_model.n_gram_probability(n_gram[1:])
            
        if it[1][n_gram[-1]] != 0:
            prob += max(it[1][n_gram[-1]] - self.discount, 0) / it[0]

        return prob


class KneserNeyBaseModel(NGramModel):
    """
    Um modelo base utilizando a técnica de Kneser-Ney, operando no nível de unigramas (n=1).
    """

    def __init__(self, train_text, vocab_size=None):
        super().__init__(train_text, n=1, vocab_size=vocab_size)

        base_cnt = defaultdict(set)
        for i in range(1, len(train_text)):
            base_cnt[train_text[i]].add(train_text[i - 1])

        cnt = 0
        for word in base_cnt:
            cnt += len(base_cnt[word])

        self.prob = defaultdict(float)
        for word in base_cnt:
            self.prob[word] = len(base_cnt[word]) / cnt

    def n_gram_probability(self, n_gram):
        """
        Retorna a probabilidade do unigrama baseada nas contagens de continuação do Kneser-Ney.
        """
        assert len(n_gram) == 1
        ret_prob = self.prob[n_gram[0]]

        if ret_prob == 0:
            return 1 / self.vocab_size
        else:
            return ret_prob


class TrigramBackoff:
    """
    Um modelo completo de trigramas com desconto e recuo (backoff). Utiliza um modelo Kneser-Ney como base.
    """

    def __init__(self, train_text, delta=0.9):
        self._is_empty = len(train_text) == 0
        if self._is_empty:
            # Modelo vazio: não há dados de treino. Retornará probabilidade uniforme.
            self.vocab_size = 29794
            self.base = None
            self.bigram = None
            self.trigram = None
            import warnings
            warnings.warn(
                "TrigramBackoff criado com train_text vazio. "
                "Todas as probabilidades retornarão 1/vocab_size."
            )
        else:
            self.base = KneserNeyBaseModel(train_text)
            self.bigram = DiscountBackoffModel(
                train_text, self.base, n=2, delta=delta)
            self.trigram = DiscountBackoffModel(
                train_text, self.bigram, n=3, delta=delta)

    def n_gram_probability(self, n_gram):
        """
        Retorna a probabilidade final de um trigrama fornecido.
        """
        assert len(n_gram) == 3
        if self._is_empty:
            return 1.0 / self.vocab_size
        return self.trigram.n_gram_probability(n_gram)