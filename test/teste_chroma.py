from pathlib import Path
import chromadb #biblioteca para criar e gerenciar bancos de dados de vetores usando a biblioteca Chroma

client = chromadb.PersistentClient(path=str(Path(__file__).resolve().parent.parent / "chroma_db")) #cria um cliente persistente do ChromaDB, que permite armazenar e recuperar vetores de embeddings de forma persistente no diretório especificado ("chroma_db")

colecoes = client.list_collections() #lista todas as coleções existentes no banco de dados ChromaDB
print("Coleções encontradas:")
for c in colecoes:
    print(f" - {c.name}") #imprime o nome de cada coleção encontrada no banco de dados ChromaDB

for c in colecoes:
    colecao = client.get_collection(c.name) #obtém a coleção correspondente ao nome da coleção atual
    print(f"\nColeção '{c.name}': {colecao.count()} chunks") #imprime o nome da coleção e a quantidade de chunks (partes de texto) armazenados nela