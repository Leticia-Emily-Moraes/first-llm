import chromadb
import ollama

client = chromadb.PersistentClient(path='../chroma_db')
colecao = client.get_collection("student_papers")

def gerar_embeddings(texto):
    resposta = ollama.embed(model="nomic-embed-text", input=texto)
    return resposta["embeddings"][0]

def buscar(pergunta: str, n_resultados: int = 3):
    vetor = gerar_embeddings(pergunta)
    return colecao.query(query_embeddings=[vetor], n_results=n_resultados)

def montar_prompt(pergunta: str, n_resultados: int = 3) -> str:
    resultados = buscar(pergunta, n_resultados)
    chunks = resultados["documents"][0]
    contexto = "\n\n---\n\n".join(chunks)

    prompt = f"""Use o contexto abaixo para responder a pergunta. Se a resposta não estiver no contexto, diga que não sabe.

Contexto:
{contexto}

Pergunta: {pergunta}

Resposta:"""
    return prompt

def responder(pergunta: str, n_resultados: int = 5) -> str:
    prompt = montar_prompt(pergunta, n_resultados)
    print("=== PROMPT ENVIADO ===")
    print(prompt)
    print("=== FIM DO PROMPT ===\n")
    resposta = ollama.chat(
        model="llama3.1:8b",
        messages=[{"role": "user", "content": prompt}],
    )
    return resposta["message"]["content"]

if __name__ == "__main__":
    pergunta = "qual é a data da semana de provas do 1º semestre?"
    print(responder(pergunta))
