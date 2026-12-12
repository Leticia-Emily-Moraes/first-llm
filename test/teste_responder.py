import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) #permite importar o rag.py da pasta de cima, rodando de qualquer diretório
from rag import responder

if __name__ == "__main__":
    pergunta = "qual é a data da semana de provas do 1º semestre?"
    print(responder(pergunta))
