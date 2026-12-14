# Consulta RAG local: recebe uma pergunta, busca os trechos mais relevantes na coleção
# criada pelo ingest.py (busca híbrida: vetor + palavra-chave), monta um prompt com esses
# trechos e pede a resposta ao LLM no Ollama.
# Requer: servidor Ollama rodando, modelos EMBED_MODEL e LLM_MODEL baixados e o ingest.py já executado.

import os #leitura das variáveis de ambiente (modelos do Ollama)
import re #separa o texto em palavras para a busca por palavra-chave
import unicodedata #remove acentos, para "agronegocio" e "agronegócio" serem a mesma palavra
from pathlib import Path #usado para montar o caminho do banco a partir da pasta deste script
import chromadb #cliente do ChromaDB, para abrir o banco criado pelo ingest.py
import ollama #cliente Python do servidor Ollama local (embeddings e chat)
from dotenv import load_dotenv #lê o arquivo .env (mesmas variáveis usadas pelo ingest.py)
from rank_bm25 import BM25Okapi #BM25: ranking clássico por palavra-chave (o mesmo princípio de buscadores como Elasticsearch)

# ---------------------------------------------------------------- configuração

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env") #carrega o .env do projeto; variáveis já definidas no ambiente têm prioridade
PERSIST_DIR = str(BASE_DIR / "chroma_db") #mesmo caminho usado pelo ingest.py (relativo ao script, não ao diretório atual)
COLLECTION_NAME = "student_papers" #precisa ser igual ao COLLECTION_NAME do ingest.py
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3") #precisa ser o mesmo modelo usado na ingestão; vetores de modelos diferentes não são comparáveis e a busca retornaria lixo
LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.1:8b") #modelo de chat que gera a resposta final
QUERY_PREFIX = "search_query: " if EMBED_MODEL.startswith("nomic-embed-text") else "" #só o nomic-embed-text usa prefixo de tarefa (par do "search_document: " do ingest.py); o bge-m3 não usa
NUM_CTX = 16384 #janela de contexto do LLM em tokens; o padrão do Ollama é bem menor e, quando o prompt passa dele, o início (instruções + primeiros trechos) é cortado SEM aviso. O pior caso aqui (12 chunks + 3 documentos expandidos) passa de 10 mil tokens
N_RESULTADOS = 12 #quantos chunks entram no contexto depois da fusão das duas buscas
N_CANDIDATOS = 30 #quantos candidatos cada busca (vetor e palavra-chave) traz antes da fusão
RRF_K = 60 #constante da Reciprocal Rank Fusion; 60 é o valor do artigo original e quase nunca precisa mudar
MAX_CHUNKS_POR_DOCUMENTO = 10 #documentos com mais chunks que isso não são expandidos para o texto completo (ex: regimentos extensos), para não estourar o contexto do LLM
MAX_DOCUMENTOS_EXPANDIDOS = 3 #teto de segurança; na prática, a margem de relevância abaixo decide quantos entram
MARGEM_RELEVANCIA = 0.15 #um arquivo só é expandido se a distância do seu melhor chunk estiver a no máximo 15% da distância do melhor arquivo encontrado; deixa passar empates genuínos (dois documentos muito parecidos) sem deixar passar arquivos que só bateram de raspão

client = chromadb.PersistentClient(path=PERSIST_DIR) #abre o banco em disco
colecao = client.get_collection(COLLECTION_NAME) #falha aqui se a coleção não existir, ou seja, se o ingest.py ainda não foi executado
_modelo_indice = (colecao.metadata or {}).get("embed_model")
if _modelo_indice and _modelo_indice != EMBED_MODEL:
    raise SystemExit(f"Índice criado com '{_modelo_indice}', mas OLLAMA_EMBED_MODEL é '{EMBED_MODEL}'. Rode o ingest.py de novo.") #vetores de modelos diferentes não são comparáveis

# ---------------------------------------------------------------- índice de palavras-chave

def tokenizar(texto: str) -> list[str]:
    #Minúsculas, sem acentos, só palavras: "Agronegócio:" -> ["agronegocio"].
    sem_acento = unicodedata.normalize("NFKD", texto.lower()).encode("ascii", "ignore").decode()
    return re.findall(r"\w+", sem_acento)

_todos = colecao.get(include=["documents"]) #o BM25 roda em memória; com algumas centenas de chunks, montar o índice leva milissegundos
_ids_bm25 = _todos["ids"]
_bm25 = BM25Okapi([tokenizar(t) for t in _todos["documents"]])

# ---------------------------------------------------------------- busca

def gerar_embedding(texto: str) -> list[float]:
    #Converte uma pergunta em vetor usando o mesmo modelo da ingestão.
    resposta = ollama.embed(model=EMBED_MODEL, input=QUERY_PREFIX + texto)
    return resposta["embeddings"][0] #o Ollama devolve uma lista de vetores (um por texto enviado); aqui há só um

def buscar_por_palavra_chave(pergunta: str, n: int = N_CANDIDATOS) -> list[str]:
    #Devolve os ids dos n chunks com maior pontuação BM25 (só os que têm ao menos uma palavra em comum com a pergunta).
    scores = _bm25.get_scores(tokenizar(pergunta))
    melhores = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [_ids_bm25[i] for i in melhores if scores[i] > 0]

def buscar(pergunta: str, n_resultados: int = N_RESULTADOS, hibrida: bool = True):
    #Busca híbrida: junta o ranking por vetor (significado) com o ranking por palavra-chave (termos exatos,
    #como nomes de disciplina, siglas e nomes de pessoas) usando Reciprocal Rank Fusion: cada chunk ganha
    #1/(RRF_K + posição) em cada lista em que aparece; quem vai bem nas duas sobe. Com hibrida=False, só vetor.
    #O retorno tem o formato do Chroma (listas aninhadas, índice [0]), já na ordem final de relevância;
    #"distances" é sempre a distância vetorial, usada pela margem de relevância em buscar_expandido.
    vetor = gerar_embedding(pergunta)
    if not hibrida:
        return colecao.query(query_embeddings=[vetor], n_results=n_resultados)

    ids_vetor = colecao.query(query_embeddings=[vetor], n_results=N_CANDIDATOS, include=[])["ids"][0]
    ids_palavra = buscar_por_palavra_chave(pergunta)
    pontuacao = {}
    for lista in (ids_vetor, ids_palavra):
        for posicao, id_chunk in enumerate(lista, start=1):
            pontuacao[id_chunk] = pontuacao.get(id_chunk, 0) + 1 / (RRF_K + posicao)
    ids_finais = sorted(pontuacao, key=pontuacao.get, reverse=True)[:n_resultados]

    r = colecao.query(query_embeddings=[vetor], ids=ids_finais, n_results=len(ids_finais)) #traz texto, metadados e distância só desses ids
    por_id = {i: (doc, meta, dist) for i, doc, meta, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])}
    return {
        "ids": [ids_finais],
        "documents": [[por_id[i][0] for i in ids_finais]],
        "metadatas": [[por_id[i][1] for i in ids_finais]],
        "distances": [[por_id[i][2] for i in ids_finais]],
    }

def buscar_expandido(pergunta: str, n_resultados: int = N_RESULTADOS, hibrida: bool = True):
    #Além dos chunks mais parecidos, traz o texto completo dos documentos pequenos e realmente relevantes.
    #"Relevante" aqui é relativo: compara a distância de cada arquivo com a do melhor arquivo encontrado,
    #não um número fixo de arquivos — assim empates genuínos (dois documentos parecidos) entram os dois,
    #mas um arquivo que só apareceu de raspão no top-k não é expandido.
    resultados = buscar(pergunta, n_resultados, hibrida)
    metadados = resultados["metadatas"][0]
    distancias = resultados["distances"][0]

    # menor distância encontrada por arquivo
    melhor_distancia_por_arquivo = {}
    for meta, dist in zip(metadados, distancias):
        sf = meta.get("source_file")
        if not sf:
            continue
        if sf not in melhor_distancia_por_arquivo or dist < melhor_distancia_por_arquivo[sf]:
            melhor_distancia_por_arquivo[sf] = dist

    arquivos_para_expandir = []
    if melhor_distancia_por_arquivo:
        melhor_distancia_geral = min(melhor_distancia_por_arquivo.values())
        limite = melhor_distancia_geral * (1 + MARGEM_RELEVANCIA)
        arquivos_ordenados = list(melhor_distancia_por_arquivo) #ordem de primeira aparição = ordem de relevância da busca (na híbrida, não é a mesma da distância vetorial)
        arquivos_para_expandir = [sf for sf in arquivos_ordenados if melhor_distancia_por_arquivo[sf] <= limite][:MAX_DOCUMENTOS_EXPANDIDOS]

    # texto completo dos documentos pequenos e relevantes, na ordem original (ids sequenciais gerados pelo ingest.py)
    expandidos = {}
    for sf in arquivos_para_expandir:
        doc_completo = colecao.get(where={"source_file": sf}, include=["documents"])
        if len(doc_completo["ids"]) > MAX_CHUNKS_POR_DOCUMENTO:
            continue
        expandidos[sf] = [texto for _, texto in sorted(zip(doc_completo["ids"], doc_completo["documents"]))]

    # monta a lista final na ordem de relevância; um documento expandido entra inteiro, uma vez só,
    # no lugar do seu primeiro chunk do top-k, em vez de aparecer picotado e fora de ordem
    resultado = []
    arquivos_vistos = set()
    for texto, meta in zip(resultados["documents"][0], metadados):
        sf = meta.get("source_file", "desconhecido")
        if sf not in expandidos:
            resultado.append((sf, texto))
        elif sf not in arquivos_vistos:
            arquivos_vistos.add(sf)
            resultado.extend((sf, t) for t in expandidos[sf])

    return resultado #lista de (arquivo, texto)

# ---------------------------------------------------------------- geração

def montar_prompt(pergunta: str, n_resultados: int = N_RESULTADOS) -> str:
    #Monta a mensagem do usuário: trechos recuperados + pergunta. As regras de comportamento ficam só na mensagem de sistema, para não haver duas instruções diferentes sobre o que fazer quando a resposta não está no contexto.
    chunks = buscar_expandido(pergunta, n_resultados)
    contexto = "\n\n---\n\n".join(texto for _, texto in chunks) #o nome do arquivo já vem embutido no início de cada chunk (feito no ingest.py), não precisa marcar de novo aqui

    prompt = f"""Contexto:
{contexto}

Pergunta: {pergunta}"""
    return prompt

def responder(pergunta: str, n_resultados: int = N_RESULTADOS) -> str:
    #Pipeline completo: busca, monta o prompt e pede a resposta ao LLM.
    print("=== COMEÇO DO PROMPT ===")
    prompt = montar_prompt(pergunta, n_resultados)
    print(prompt)
    print("=== FIM DO PROMPT ===")
    resposta = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system", #regras fixas de comportamento; modelos pequenos (8B) tendem a "completar" com conhecimento geral, então a restrição é repetida de forma bem explícita
                "content": (
                    "Você responde em português, SOMENTE com base no contexto fornecido pelo usuário. "
                    "O contexto tem vários trechos separados por '---'; leia todos antes de responder, "
                    "a resposta pode estar em qualquer um deles e pode exigir juntar informações de trechos diferentes. "
                    "Nunca use conhecimento geral, suposições ou exemplos inventados. "
                    "Só se a informação pedida realmente não aparecer em nenhum trecho, responda "
                    "exatamente: 'Não encontrei essa informação nos documentos.'"
                ),
            },
            {"role": "user", "content": prompt}, #contexto + pergunta; cada pergunta é independente, não há histórico de conversa
        ],
        options={
            "num_ctx": NUM_CTX, #ver comentário na configuração
            "temperature": 0, #respostas factuais e reproduzíveis: a mesma pergunta com o mesmo contexto gera a mesma resposta
        },
    )
    return resposta["message"]["content"]

# ---------------------------------------------------------------- interface de terminal

if __name__ == "__main__": #só executa quando rodado direto (python rag.py), não quando importado
    print("RAG local pronto. Digite 'sair' para encerrar.\n")
    while True:
        pergunta = input("Pergunta: ").strip()
        if pergunta.lower() in ("sair", "exit", "quit"):
            break
        if not pergunta:
            continue #ignora Enter vazio em vez de consultar o modelo
        print("\n" + responder(pergunta) + "\n")
