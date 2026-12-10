import logging #biblioteca de log para registrar mensagens de depuração, informações, avisos e erros
import sys #biblioteca para interagir com o interpretador Python e acessar argumentos de linha de comando
from pathlib import Path #biblioteca para manipular caminhos de arquivos e diretórios de forma independente do sistema operacional
import chromadb #biblioteca para criar e gerenciar bancos de dados de vetores usando a biblioteca Chroma

from langchain_community.document_loaders import (PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader) #biblioteca para carregar documentos PDF e arquivos de texto
from langchain_text_splitters import RecursiveCharacterTextSplitter #biblioteca para dividir textos em partes menores com base em caracteres e recursivamente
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
            loader = UnstructuredWordDocumentLoader(str(path)) #carregador de Word (.doc via LibreOffice, .docx nativo)
            docs = loader.load() 

        else:
            return []
        
        for doc in docs:
            doc.metadata["source_file"] = path.name #adiciona o nome do arquivo como metadado em cada documento carregado
        return docs #retorna a lista de documentos carregados
    except Exception as e:
        logger.error(f"Falha ao carregar {path.name}: {e}") #registra um erro caso ocorra uma exceção durante o carregamento do arquivo
        return []

def load_documents():
    if not DOCS_DIR.exists() or not any(DOCS_DIR.iterdir()): #verifica se o diretório de documentos existe e se contém arquivos; caso contrário, registra um erro e encerra o programa
        logger.error(f"Pasta '{DOCS_DIR}' não existe ou está vazia. Coloque arquivos nela antes de rodar")
        sys.exit(1) #encerra o programa com um código de saída 1, indicando que ocorreu um erro
        
    all_docs = [] #cria uma lista para armazenar todos os documentos carregados
    files = [f for f in DOCS_DIR.iterdir() if f.is_file()] #cria uma lista de todos os arquivos no diretório de documentos, ignorando subdiretórios
    skipped = [] #cria uma lista para armazenar os arquivos que serão ignorados devido a extensões não suportadas
        
    for path in files:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS: #verifica se a extensão do arquivo não está na lista de extensões suportadas; caso contrário, adiciona o nome do arquivo à lista de arquivos ignorados e continua para o próximo arquivo
            skipped.append(path.name) #adiciona o nome do arquivo à lista de arquivos ignorados
            continue
        docs = load_single_file(path) #carrega o arquivo usando a função load_single_file e armazena os documentos resultantes na variável docs
        if docs:
                all_docs.append((path.name, docs)) #adiciona uma tupla contendo o nome do arquivo e a lista de documentos carregados à lista all_docs
    if skipped:
        logger.warning(f"{len(skipped)} arquivos com extensão não suportada foram ignorados: {skipped}") #registra um aviso indicando quantos arquivos foram ignorados devido a extensões não suportadas e lista os nomes desses arquivos
        
    loaded_files = [name for name, _ in all_docs] #cria uma lista contendo apenas os nomes dos arquivos que foram carregados com sucesso
    failed_files = [f.name for f in files if f.suffix.lower() in SUPPORTED_EXTENSIONS and f.name not in loaded_files] #cria uma lista contendo os nomes dos arquivos que falharam ao serem carregados, filtrando apenas os arquivos com extensões suportadas
    if failed_files:
        logger.warning(f"{len(failed_files)} arquivo(s) falharam no carregamento: {failed_files}") #registra um aviso indicando quantos arquivos falharam ao serem carregados e lista os nomes desses arquivos
        
    flat_docs = [doc for _, docs in all_docs for doc in docs]
    logger.info(f"{len(loaded_files)} arquivo(s) carregado(s) com sucesso, {len(flat_docs)} documento(s) no total") #registra uma mensagem informando quantos arquivos foram carregados com sucesso e o número total de documentos resultantes
    return flat_docs #retorna a lista de documentos carregados, achatada em uma única lista

def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"{len(docs)} documento(s) -> {len(chunks)} chunk(s) de até {CHUNK_SIZE} caracteres com {CHUNK_OVERLAP} de sobreposição") #registra uma mensagem informando quantos documentos foram divididos em quantos chunks, com o tamanho máximo de cada chunk e a sobreposição entre eles
    return chunks

def index_chunks(chunks):
    if not chunks: #verifica se a lista de chunks está vazia; caso esteja, registra um erro e encerra o programa
        logger.error("Nenhum chunk para indexar. Encerrando.")
        sys.exit(1) #encerra o programa com um código de saída 1, indicando que ocorreu um erro
    
    embedding = OllamaEmbeddings(model=EMBED_MODEL) #cria um objeto de embeddings usando o modelo especificado
    
    client = chromadb.PersistentClient(path=PERSIST_DIR) #cria um cliente persistente do ChromaDB, que permite armazenar e recuperar vetores de embeddings de forma persistente no diretório especificado (PERSIST_DIR)
    try:
        client.delete_collection("student_papers")
        logger.info("Coleção 'student_papers' existente removida antes de reindexar")
    except Exception:
        logger.info("Nenhuma coleção anterior encontrada, criando do zero")
    
    vectorstore = Chroma(
        collection_name="student_papers",
        embedding_function=embedding,
        persist_directory=PERSIST_DIR,
    ) #cria um objeto de armazenamento de vetores usando a biblioteca Chroma, especificando o nome da coleção, a função de embeddings e o diretório de persistência
    
    total = len(chunks)
    indexed = 0
    for i in range(0, total, BATCH_SIZE): #itera sobre os chunks em lotes de tamanho BATCH_SIZE, processando cada lote separadamente
        batch = chunks[i : i + BATCH_SIZE] #cria um lote de chunks a partir da lista de chunks, selecionando os elementos do índice i até i + BATCH_SIZE
        try:
            vectorstore.add_documents(batch) #adiciona o lote de chunks ao armazenamento de vetores
            indexed += len(batch) #atualiza o contador de chunks indexados
            logger.info(f"Lote {i // BATCH_SIZE + 1}: {indexed}/{total} chunks indexados") #registra uma mensagem informando quantos chunks foram indexados até o momento
        except Exception as e:
            logger.error(f"Falha ao indexar lote {i // BATCH_SIZE + 1} (chunks {i}-{i + len(batch)}): {e}") #registra um erro caso ocorra uma exceção durante a indexação do lote de chunks
    logger.info(f"Indexação concluída: {indexed}/{total} chunks persistidos em '{PERSIST_DIR}/'") #registra uma mensagem informando que a indexação foi concluída, indicando quantos chunks foram persistidos no diretório especificado
    return vectorstore #retorna o objeto de armazenamento de vetores após a indexação dos chunks

def main():
    docs = load_documents() #carrega os documentos do diretório especificado usando a função load_documents
    chunks = split_documents(docs) #divide os documentos carregados em chunks usando a função split_documents
    index_chunks(chunks) #indexa os chunks resultantes usando a função index_chunks, que cria embeddings e armazena os vetores no diretório especificado

if __name__ == "__main__":
    main()
    
