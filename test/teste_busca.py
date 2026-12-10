import chromadb
import ollama

client = chromadb.PersistentClient(path='../chroma_db') #cria um cliente persistente do ChromaDB, que permite armazenar e recuperar vetores de embeddings de forma persistente no diretório especificado ("chroma_db")
colecao = client.get_collection("student_papers") #obtém a coleção "student_papers" do ChromaDB

def gerar_embedding(texto: str) -> list[float]:
    resposta = ollama.embed(model="nomic-embed-text",input=texto) #gera o embedding do texto usando o modelo "nomic-embed-text" da biblioteca Ollama
    return resposta['embeddings'][0] #retorna o vetor de embedding gerado para o texto fornecido

def buscar(pergunta: str, n_resultados: int = 3):
    vetor = gerar_embedding(pergunta) #gera o embedding da pergunta fornecida usando a função gerar_embedding
    return colecao.query(query_embeddings=[vetor], n_results=n_resultados) #realiza uma consulta na coleção "student_papers" do ChromaDB usando o vetor de embedding da pergunta, retornando os n_resultados mais próximos com base na similaridade de embeddings

if __name__ == "__main__":
    pergunta = "quais foram os alunos selecionados para o projeto A Inteligência Artificial e as relações de ensino-aprendizagem?"
    print(f"Pergunta enviada: {pergunta}")
    resultados = buscar(pergunta, n_resultados=10)
    
    for i, doc in enumerate(resultados["documents"][0]):
        distancia = resultados["distances"][0][i]
        id_chunk = resultados["ids"][0][i]
        print(f"--- Resultado {i + 1} (id: {id_chunk}, distância: {distancia:.4f}) ---")
        print(doc[:300])
        print()
