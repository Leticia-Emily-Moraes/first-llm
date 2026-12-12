import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) #permite importar o rag.py da pasta de cima, rodando de qualquer diretório
from rag import montar_prompt

if __name__ == "__main__":
    pergunta = "do que se trata o projeto sobre inteligência artificial e ensino-aprendizagem?"
    print(montar_prompt(pergunta))
