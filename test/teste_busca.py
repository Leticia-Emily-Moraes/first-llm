import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) #permite importar o rag.py da pasta de cima, rodando de qualquer diretório
from rag import buscar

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
