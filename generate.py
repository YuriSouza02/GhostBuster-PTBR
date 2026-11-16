"""
Modificações:
1. Unificação de Datasets
3. WordNet configurado para buscar sinônimos em português (lang='por')
4. Substituição do modelo Pegasus por um modelo PTT5 (português) para paráfrases 
5. atualização da extração de logprobs para utilizar LLaMA-3 e Sabiá.
6. REQUERIMENTO DE DADOS EXTERNOS: Este script é opcional. Os textos humanos e sintéticos
   devem agora ser fornecidos externamente nas pastas data/textos/human e data/textos/IA.
   As funções de geração via OpenAI e formatação de dados são mantidas apenas para
   data augmentation e experimentos adicionais.
7. Documentação atualizada refletindo que os dados de treino vêm de fontes externas e não são mais gerados internamente por este script.
8. Caminho dos datasets atualizado para data/textos/IA (maiúsculo) conforme especificação do pipeline.
"""

"""
Problemas:
1. ainda tem que ver os prompts. Modifica-los se necessário.
"""
import argparse
import openai
import re
import tqdm
import os
import math
import nltk
import numpy as np
import string
import torch

from nltk.corpus import wordnet
from datasets import load_dataset
from tenacity import (
    retry,
    stop_after_attempt,
    wait_random_exponential,
)
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM

from utils.generate import generate_documents
from utils.write_logprobs import write_logprobs, write_llama_logprobs
from utils.symbolic import convert_file_to_logprob_file
from utils.load import Dataset, get_generate_dataset

nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("punkt")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Dispositivo utilizado:", device)

human_dir = "data/human"
ia_dir = "data/IA"

textos_dataset = [
    Dataset("normal", human_dir),
    Dataset("normal", ia_dir),
]
generate_dataset_fn = get_generate_dataset(*textos_dataset)

prompt_types = ["ai_padrao", "ai_prompt1", "ai_prompt2", "ai_escrita", "ai_semantico"]
html_replacements = [
    ("&amp;", "&"),
    ("&lt;", "<"),
    ("&gt;", ">"),
    ("&quot;", '"'),
    ("&apos;", "'"),
]

perturb_char_names = [
    "char_basic",
    "char_space",
    "char_cap",
    "word_adj",
    "word_syn",
]
perturb_char_sizes = [0, 1, 2, 3, 4, 5, 10, 20, 50, 100, 200]

perturb_sent_names = ["sent_adj", "sent_paraph", "para_adj", "para_paraph"]
perturb_sent_sizes = list(range(11))


def closest_synonym(word):
    """
    Encontra o sinônimo mais próximo de uma palavra utilizando o WordNet em português.
    """
    synonyms = wordnet.synsets(word, lang='por')
    if not synonyms:
        return None
    closest_synset = synonyms[0]
    for synset in synonyms[1:]:
        if len(synset.lemmas(lang='por')) > len(closest_synset.lemmas(lang='por')):
            closest_synset = synset
    for lemma in closest_synset.lemmas(lang='por'):
        if lemma.name() != word:
            return lemma.name()
    return None


def html_replace(text):
    """
    Substitui as entidades HTML mais comuns por seus respectivos caracteres literais.
    """
    for replacement in html_replacements:
        text = text.replace(replacement[0], replacement[1])
    return text


@retry(wait=wait_random_exponential(min=1, max=60), stop=stop_after_attempt(6))
def openai_backoff(**kwargs):
    """
    Executa chamadas para a API da OpenAI incorporando uma política de backoff exponencial em caso de falha.
    """
    return openai.ChatCompletion.create(**kwargs)


def round_to_100(n):
    """
    Arredonda um número para o múltiplo de 100 mais próximo.
    """
    return int(round(n / 100.0)) * 100


def get_text_prompts(words, context):
    """
    Gera uma lista de prompts em português baseados em um contexto e limite de palavras para instruir a IA.
    """
    return [
        f'Escreva um texto de aproximadamente {words} palavras sobre o seguinte tema: "{context}".',
        f'Você é um especialista. Escreva um artigo respondendo a "{context}" contendo cerca de {words} palavras.',
        f'Olá! Preciso de um texto de {words} palavras baseado no seguinte contexto: "{context}". Pode me ajudar a escrever?',
        f'Por favor, elabore um texto bem estruturado sobre "{context}".',
        f'Escreva um texto em linguagem clara e objetiva de {words} palavras sobre "{context}".',
        f'Escreva um texto utilizando frases curtas e diretas em {words} palavras a respeito do tema "{context}".',
    ]


def generate_logprobs(generate_dataset_fn, llama3_model=None, sabia_model=None):
    """
    Itera sobre o dataset e extrai as probabilidades (logprobs) utilizando os modelos de IA otimizados para português.
    """
    files = generate_dataset_fn(lambda f: f)

    for file in tqdm.tqdm(files):
        if "logprobs" in file:
            continue

        base_path = os.path.dirname(file) + "/logprobs"
        if not os.path.exists(base_path):
            os.makedirs(base_path)

        with open(file, "r", encoding="utf-8") as f:
            doc = f.read().strip()

        llama3_file = convert_file_to_logprob_file(file, "llama3")
        if llama3_model and not os.path.exists(llama3_file):
            write_llama_logprobs(doc, llama3_file, llama3_model)

        sabia_file = convert_file_to_logprob_file(file, "sabia")
        if sabia_model and not os.path.exists(sabia_file):
            write_llama_logprobs(doc, sabia_file, sabia_model)


def perturb_char_basic(doc, n=1):
    """
    Aplica perturbações aleatórias básicas em nível de caractere (troca, deleção, inserção) no documento.
    """
    if len(doc) < 2:
        return doc
    for _ in range(n):
        peturb_type = np.random.choice(["swap", "delete", "insert"])
        if peturb_type == "swap":
            idx = np.random.randint(len(doc) - 1)
            doc = doc[:idx] + doc[idx + 1] + doc[idx] + doc[idx + 2 :]
        elif peturb_type == "delete" and len(doc) > 1:
            idx = np.random.randint(len(doc))
            doc = doc[:idx] + doc[idx + 1 :]
        elif peturb_type == "insert":
            idx = np.random.randint(len(doc))
            doc = doc[:idx] + np.random.choice(list(string.ascii_letters)) + doc[idx:]
    return doc


def perturb_char_space(doc, n=1):
    """
    Adiciona ou remove espaços aleatórios em um documento.
    """
    if len(doc) < 2:
        return doc
    for _ in range(n):
        perturb_type = np.random.choice(["insert", "delete"])
        if perturb_type == "insert":
            idx = np.random.randint(len(doc))
            doc = doc[:idx] + " " + doc[idx:]
        elif perturb_type == "delete":
            space_indices = [idx for idx, c in enumerate(doc) if c == " " or c == "\n"]
            if len(space_indices) > 0:
                idx = np.random.choice(space_indices)
                doc = doc[:idx] + doc[idx + 1 :]
    return doc


def perturb_char_cap(doc, n=1):
    """
    Inverte de forma aleatória a capitalização (maiúscula/minúscula) de letras no documento.
    """
    if len(doc) < 2:
        return doc
    for _ in range(n):
        idx = np.random.randint(len(doc))
        if doc[idx].isalpha():
            if doc[idx].isupper():
                doc = doc[:idx] + doc[idx].lower() + doc[idx + 1 :]
            else:
                doc = doc[:idx] + doc[idx].upper() + doc[idx + 1 :]
    return doc


def perturb_word_adj(doc, n=1):
    """
    Troca aleatoriamente pares de palavras adjacentes no texto.
    """
    words = doc.split(" ")
    if len(words) < 2:
        return doc
    for _ in range(n):
        idx = np.random.randint(len(words) - 1)
        words[idx], words[idx + 1] = words[idx + 1], words[idx]
    return " ".join(words)


def perturb_word_syn(doc, n=1):
    """
    Substitui aleatoriamente palavras do documento por seus sinônimos em português utilizando o WordNet.
    """
    words = doc.split(" ")
    if len(words) < 2:
        return doc
    for _ in range(n):
        idx = np.random.randint(len(words))
        word = words[idx]
        synonym = closest_synonym(word)
        if synonym:
            words[idx] = synonym
    return " ".join(words)


def main():
    """
    Função principal que processa os argumentos e orquestra as etapas de formatação, geração de dados da IA, extração de logprobs e execução de perturbações em português.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    
    parser.add_argument("--format_human", action="store_true")
    parser.add_argument("--generate_prompts", action="store_true")
    parser.add_argument("--generate_ai", action="store_true")
    
    parser.add_argument("--logprobs", action="store_true")
    parser.add_argument("--logprob_models", action="store_true")
    
    parser.add_argument("--gen_perturb_char", action="store_true")
    parser.add_argument("--logprob_perturb_char", action="store_true")
    
    parser.add_argument("--gen_perturb_sent", action="store_true")
    parser.add_argument("--logprob_perturb_sent", action="store_true")
    
    args = parser.parse_args()
    np.random.seed(args.seed)

    if args.format_human:
        print("Formatando documentos Humanos...")
        os.makedirs("data/textos/human", exist_ok=True)
        
        with open("data/textos/raw/train.source", "r", encoding="utf-8") as f:
            pbar = tqdm.tqdm(total=1000)
            for idx, doc in enumerate(f):
                if idx >= 1000:
                    break
                doc = doc.strip().replace("\n\n", "\n")
                doc = html_replace(doc)
                with open(f"data/textos/human/{idx + 1}.txt", "w", encoding="utf-8") as out_f:
                    out_f.write(doc)
                pbar.update(1)
            pbar.close()

    if args.generate_prompts:
        print("Gerando prompts descritivos para a IA...")
        os.makedirs("data/textos/prompts", exist_ok=True)
        
        for idx in tqdm.tqdm(range(1, 1001)):
            with open(f"data/textos/human/{idx}.txt", "r", encoding="utf-8") as f:
                doc = f.read().strip()
            
            response = openai_backoff(
                model="gpt-3.5-turbo",
                messages=[
                    {
                        "role": "user",
                        "content": f"Com base no texto a seguir, escreva um tema curto ou comando em português sobre ele:\n\n{' '.join(doc.split(' ')[:300])}",
                    }
                ],
            )
            reply = response["choices"][0]["message"]["content"].strip()
            
            with open(f"data/textos/prompts/{idx}.txt", "w", encoding="utf-8") as f:
                f.write(reply)

    if args.generate_ai:
        print("Gerando documentos sintéticos da IA...")
        
        for p_type in prompt_types:
            os.makedirs(f"data/textos/{p_type}", exist_ok=True)

        for idx in tqdm.tqdm(range(1, 1001)):
            with open(f"data/textos/prompts/{idx}.txt", "r", encoding="utf-8") as f:
                prompt_context = f.read().strip()

            with open(f"data/textos/human/{idx}.txt", "r", encoding="utf-8") as f:
                words = round_to_100(len(f.read().split(" ")))

            prompts = get_text_prompts(words, prompt_context)

            for p_type, p_text in zip(prompt_types, prompts):
                if os.path.exists(f"data/textos/{p_type}/{idx}.txt"):
                    continue

                response = openai_backoff(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": p_text}],
                )

                reply = response["choices"][0]["message"]["content"].strip()
                reply = reply.replace("\n\n", "\n")

                with open(f"data/textos/{p_type}/{idx}.txt", "w", encoding="utf-8") as f:
                    f.write(reply)

    if args.logprobs:
        print("Gerando Logprobs base...")
        generate_logprobs(generate_dataset_fn)

    if args.logprob_models:
        print("Carregando Modelos de IA avançados...")
        llama3 = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B").to(device)
        print("Modelos carregados.")
        generate_logprobs(generate_dataset_fn, llama3_model=llama3)

    if args.gen_perturb_char:
        print("Gerando perturbações em nível de caractere...")
        perturb_char_word_fns = {
            "char_basic": perturb_char_basic,
            "char_space": perturb_char_space,
            "char_cap": perturb_char_cap,
            "word_adj": perturb_word_adj,
            "word_syn": perturb_word_syn,
        }

        os.makedirs("data/perturb", exist_ok=True)
        files = generate_dataset_fn(lambda f: f, verbose=False)
        indices = np.arange(len(files))
        np.random.shuffle(indices)
        subset_indices = indices[:200]

        labels = [0 if "human" in files[i] else 1 for i in subset_indices]
        
        with open("data/perturb/labels.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(map(str, labels)))

        for n in tqdm.tqdm(perturb_char_sizes):
            for perturb_type, func in perturb_char_word_fns.items():
                os.makedirs(f"data/perturb/{perturb_type}/{n}", exist_ok=True)

                for idx, file_idx in enumerate(subset_indices):
                    with open(files[file_idx], "r", encoding="utf-8") as f:
                        doc = f.read().strip()
                    perturb_doc = func(doc, n=n)
                    with open(f"data/perturb/{perturb_type}/{n}/{idx}.txt", "w", encoding="utf-8") as f:
                        f.write(perturb_doc)

    if args.logprob_perturb_char:
        perturb_datasets = [
            Dataset("normal", f"data/perturb/{p_type}/{n}")
            for p_type in perturb_char_names
            for n in perturb_char_sizes
        ]
        generate_logprobs(get_generate_dataset(*perturb_datasets))

    if args.gen_perturb_sent:
        print("Gerando perturbações em nível de sentenças/parágrafos...")
        tokenizer = AutoTokenizer.from_pretrained("unicamp-dl/ptt5-base-portuguese-vocab")
        model = AutoModelForSeq2SeqLM.from_pretrained("unicamp-dl/ptt5-base-portuguese-vocab").to(device)

        def paraphrase(text):
            batch = tokenizer([text], truncation=True, padding="longest", return_tensors="pt").to(device)
            translated = model.generate(**batch)
            tgt_text = tokenizer.batch_decode(translated, skip_special_tokens=True)
            return tgt_text[0]

        def perturb_sent_adj(doc, n=1):
            doc = nltk.sent_tokenize(doc, language="portuguese")
            if len(doc) < 2:
                return (" ".join(doc)).strip()
            for _ in range(n):
                idx = np.random.randint(len(doc) - 1)
                doc[idx], doc[idx + 1] = doc[idx + 1], doc[idx]
            return (" ".join(doc)).strip()

        def perturb_sent_paraph(doc, n=1):
            doc = nltk.sent_tokenize(doc, language="portuguese")
            if len(doc) < 1:
                return (" ".join(doc)).strip()
            for _ in range(n):
                idx = np.random.randint(len(doc))
                doc[idx] = paraphrase(doc[idx])
            return (" ".join(doc)).strip()

        def perturb_para_adj(doc, n=1):
            doc = doc.split("\n")
            if len(doc) < 2:
                return "\n".join(doc)
            for _ in range(n):
                idx = np.random.randint(len(doc) - 1)
                doc[idx], doc[idx + 1] = doc[idx + 1], doc[idx]
            return "\n".join(doc)

        def perturb_para_paraph(doc, n=1):
            doc = doc.split("\n")
            if len(doc) < 1:
                return "\n".join(doc)
            for _ in range(n):
                idx = np.random.randint(len(doc))
                doc[idx] = paraphrase(doc[idx])
            return "\n".join(doc)

        perturb_sent_fns = {
            "sent_adj": perturb_sent_adj,
            "sent_paraph": perturb_sent_paraph,
            "para_adj": perturb_para_adj,
            "para_paraph": perturb_para_paraph,
        }

        os.makedirs("data/perturb", exist_ok=True)
        files = generate_dataset_fn(lambda f: f, verbose=False)
        indices = np.arange(len(files))
        np.random.shuffle(indices)
        subset_indices = indices[:200]

        labels = [0 if "human" in files[i] else 1 for i in subset_indices]

        with open("data/perturb/labels.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(map(str, labels)))

        for n in tqdm.tqdm(perturb_sent_sizes):
            for perturb_type, func in perturb_sent_fns.items():
                os.makedirs(f"data/perturb/{perturb_type}/{n}", exist_ok=True)
                for idx, file_idx in enumerate(subset_indices):
                    with open(files[file_idx], "r", encoding="utf-8") as f:
                        doc = f.read().strip()
                    perturb_doc = func(doc, n=n)
                    with open(f"data/perturb/{perturb_type}/{n}/{idx}.txt", "w", encoding="utf-8") as f:
                        f.write(perturb_doc)

    if args.logprob_perturb_sent:
        perturb_datasets = [
            Dataset("normal", f"data/perturb/{p_type}/{n}")
            for p_type in perturb_sent_names
            for n in perturb_sent_sizes
        ]
        generate_logprobs(get_generate_dataset(*perturb_datasets))


if __name__ == "__main__":
    main()