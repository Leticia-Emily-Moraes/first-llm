from pathlib import Path
import chromadb

client = chromadb.PersistentClient(path=str(Path(__file__).resolve().parent.parent / "chroma_db")) #cria um cliente persistente do ChromaDB, que permite armazenar e recuperar vetores de embeddings de forma persistente no diretório especificado ("chroma_db")
colecao = client.get_collection("student_papers") #obtém a coleção "student_papers" do ChromaDB

todos = colecao.get()
textos = todos["documents"]

from collections import Counter
contagem = Counter(textos) #cria um objeto Counter para contar a ocorrência de cada texto na lista de documentos obtida da coleção "student_papers"

mais_comuns = contagem.most_common(5) #obtém os 5 textos mais comuns na coleção, juntamente com suas contagens de ocorrência
for texto, qtd in mais_comuns:
    print(f"Repetido {qtd}x: {texto[:100]}...") #imprime a quantidade de vezes que cada texto mais comum foi repetido, juntamente com os primeiros 100 caracteres do texto para referência
    print()