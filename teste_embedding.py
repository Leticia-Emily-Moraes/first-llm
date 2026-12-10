import ollama

def gerar_embedding(texto: str) -> list[float]:
    
    resposta = ollama.embed(model="nomic-embed-text", input=texto) #gera o embedding do texto usando o modelo "nomic-embed-text" da biblioteca Ollama
    return resposta['embeddings'][0] #retorna o vetor de embedding gerado para o texto fornecido

if __name__ == "__main__":
    pergunta = "O que é uma rede neural?" 
    vetor = gerar_embedding(pergunta) #chama a função gerar_embedding para obter o vetor de embedding da pergunta fornecida
    print(f"Tamanho do vetor: {len(vetor)}") #imprime o tamanho do vetor de embedding gerado
    print(f"Primeiros 5 valores: {vetor[:5]}") #imprime os primeiros 5 valores do vetor de embedding gerado 