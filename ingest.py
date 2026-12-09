import logging #biblioteca de log para registrar mensagens de depuração, informações, avisos e erros
import sys #biblioteca para interagir com o interpretador Python e acessar argumentos de linha de comando
from pathlib import Path #biblioteca para manipular caminhos de arquivos e diretórios de forma independente do sistema operacional

from langchain_community.document_loaders import (PyPDFLoader, TextLoader, UnstructuredMarkdownLoader) #biblioteca para carregar documentos PDF e arquivos de texto
from langchain_text_splitters import RecursiveCharaxterTextSplitter #biblioteca para dividir textos em partes menores com base em caracteres e recursivamente
from langchain_ollama import OllamaEmbeddings #biblioteca para gerar embeddings de texto usando o modelo Ollama
from langchain_chroma import Chroma #biblioteca para criar e gerenciar vetores de embeddings usando a biblioteca Chroma

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%d-%m-%Y %H:%M:%S"
) #configura o registro de log para exibir mensagens de nível INFO ou superior, com um formato específico que inclui a data, hora, nível de log e mensagem.
logger = logging.getLogger("ingest") #cria um objeto de logger chamado "ingest" para registrar mensagens relacionadas ao processo de ingestão de documentos

DOCS_DIR = Path("documentos") #define o diretório onde os documentos a serem processados estão localizados
PERSIST_DIR = "chroma_db" #define o diretório onde os vetores de embeddings serão armazenados
EMBED_MODEL = "nomic-embed-text" #define o modelo de embeddings a ser usado para gerar vetores de texto
CHUNK_SIZE = 1200 #define o tamanho máximo de cada chunk de texto ao dividir os documentos
CHUNK_OVERLAP = 200 #define a sobreposição entre chunks de texto ao dividir os documentos
BATCH_SIZE = 100 #define o tamanho do lote de documentos a serem processados de uma vez

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".doc", ".docx"} #define as extensões de arquivo suportadas para ingestão de documentos

def load_single_file(path: Path):
    try:
        suffix = path.suffix.lower() #obtém a extensão do arquivo em letras minúsculas
        
        if suffix == ".pdf":
            loader = PyPDFLoader(str(path)) #cria um carregador de PDF para o arquivo especificado
            docs = loader.load() #carrega o conteúdo do PDF em uma lista de documentos
            
        elif suffix in (".txt", ".md"):
            try:
                loader = TextLoader(str(path), encoding="utf-8") #cria um carregador de arquivos de texto para o arquivo especificado, usando a codificação UTF-8
                docs = loader.load()
            except UnicodeDecodeError:
                logger.error(f"Encoding utf-8 falhou em {path.name}, tentando latin-1")
                loader = TextLoader(str(path), encoding="latin-1")
                docs = loader.load()
            
        elif suffix in (".doc", ".docx"):
            loader = UnstructuredMarkdownLoader(str(path)) #cria um carregador de arquivos do Word para o arquivo especificado
            docs = loader.load() 

        else:
            return []
        
        for doc in docs:
            doc.metadata["source_file"] = path.name #adiciona o nome do arquivo como metadado em cada documento carregado
        return docs #retorna a lista de documentos carregados
    except Exception as e:
        logger.error(f"Falha ao carregar {path.name}: {e}") #registra um erro caso ocorra uma exceção durante o carregamento do arquivo
        return []
