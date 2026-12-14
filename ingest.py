# Pipeline de ingestão para RAG: lê arquivos da pasta "documentos", extrai o texto
# (com fallback de OCR para PDFs escaneados), divide em chunks, gera embeddings
# com o Ollama e grava tudo em uma coleção persistente do ChromaDB.
# Cada execução RECRIA a coleção do zero (não é incremental).

import logging #registro de mensagens (info, aviso, erro) com data/hora, em vez de usar print
import os #leitura das variáveis de ambiente (modelos do Ollama)
import sys #usado para encerrar o programa com código de saída (sys.exit)
from pathlib import Path #manipulação de caminhos de arquivos independente do sistema operacional
import chromadb #cliente nativo do ChromaDB: abre o banco persistente, apaga a coleção antiga e grava os chunks
import ollama #cliente do servidor Ollama local; mesmo cliente usado pelo rag.py, para os embeddings serem gerados do mesmo jeito nos dois lados
from dotenv import load_dotenv #lê o arquivo .env (OLLAMA_EMBED_MODEL etc.)

from langchain_community.document_loaders import (PyPDFLoader, TextLoader, UnstructuredWordDocumentLoader) #loaders de PDF (com camada de texto), texto puro e Word
from langchain_text_splitters import RecursiveCharacterTextSplitter #divide textos longos em chunks, tentando quebrar em separadores naturais (parágrafo, linha, palavra)
from langchain_core.documents import Document #formato padrão de documento do LangChain (page_content + metadata); usado para devolver o resultado do OCR igual aos outros loaders

from pdf2image import convert_from_path #converte cada página de um PDF em imagem (requer o Poppler instalado no sistema)
import pytesseract #interface Python para o Tesseract (OCR); requer o Tesseract e o pacote de idioma "por" instalados no sistema

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%d-%m-%Y %H:%M:%S"
) #exibe mensagens a partir do nível INFO, no formato "dd-mm-aaaa hh:mm:ss [NÍVEL] mensagem"
logger = logging.getLogger("ingest") #logger nomeado para as mensagens deste script

# ---------------------------------------------------------------- configuração

BASE_DIR = Path(__file__).resolve().parent #pasta onde este script está; evita que os caminhos dependam de onde o comando é executado
load_dotenv(BASE_DIR / ".env") #carrega o .env do projeto; variáveis já definidas no ambiente têm prioridade
DOCS_DIR = BASE_DIR / "documentos" #pasta de entrada: arquivos a serem ingeridos (subpastas não são lidas)
PERSIST_DIR = str(BASE_DIR / "chroma_db") #pasta onde o ChromaDB grava o banco em disco (str porque o chromadb espera texto)
COLLECTION_NAME = "student_papers" #nome da coleção; o script de consulta precisa usar exatamente o mesmo nome
EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "bge-m3") #modelo do Ollama que gera os embeddings; trocar o modelo exige reindexar tudo (vetores de modelos diferentes não são comparáveis)

CHUNK_SIZE = 1200 #tamanho máximo de cada chunk, em caracteres (não em tokens)
CHUNK_OVERLAP = 200 #caracteres repetidos entre chunks vizinhos, para não perder contexto cortado na fronteira
BATCH_SIZE = 100 #quantos chunks são enviados ao Ollama/Chroma por vez; um erro só perde o lote, não a execução inteira

OCR_LANG = "por" #código Tesseract do idioma do OCR (português)
OCR_DPI = 300 #resolução da imagem gerada a partir da página do PDF; mais alto lê melhor, mas é mais lento e usa mais memória
DOC_PREFIX = "search_document: " if EMBED_MODEL.startswith("nomic-embed-text") else "" #o nomic-embed-text foi treinado com prefixos de tarefa (documentos usam este, perguntas usam "search_query: ", ver rag.py); o bge-m3 não usa prefixo
MIN_CHARS_UTEIS = 50 #mínimo de caracteres (sem espaços nas pontas) para considerar que um arquivo tem texto; abaixo disso o PDF cai no OCR e, se continuar abaixo, o arquivo é descartado

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".doc", ".docx"} #extensões aceitas (em minúsculas); qualquer outra é ignorada com aviso

# ---------------------------------------------------------------- carregamento

def extrair_via_ocr(path: Path):
    #Fallback para PDFs escaneados (só imagem). Devolve uma lista de Documents, um por página.
    logger.info(f"'{path.name}': rodando OCR (pode demorar alguns segundos por página)") #o OCR é lento, então avisa que começou
    paginas = convert_from_path(str(path), dpi=OCR_DPI) #uma imagem por página; carrega todas na memória, o que pesa em PDFs muito longos
    docs = []
    for i, pagina in enumerate(paginas):
        texto = pytesseract.image_to_string(pagina, lang=OCR_LANG) #executa o Tesseract na imagem da página
        docs.append(
            Document(
                page_content=texto,
                metadata={"source_file": path.name, "page": i, "ocr": True}, #"page" começa em 0, igual ao PyPDFLoader; "ocr": True indica que o texto veio de OCR e pode conter erros de leitura
            )
        )
    total_chars = sum(len(d.page_content.strip()) for d in docs)
    logger.info(f"'{path.name}': OCR extraiu {total_chars} caracteres de {len(paginas)} página(s)") #permite conferir se o OCR realmente leu algo
    return docs

def load_single_file(path: Path):
    #Carrega um arquivo e devolve a lista de Documents. Devolve [] se o formato não é tratado,
    #se der erro ou se o arquivo não tiver texto útil; nunca levanta exceção, para não derrubar o lote.
    try:
        suffix = path.suffix.lower() #minúsculas, para tratar ".PDF" e ".pdf" igual

        if suffix == ".pdf":
            loader = PyPDFLoader(str(path)) #lê a camada de texto do PDF, uma página por Document
            docs = loader.load()
            total_chars = sum(len(d.page_content.strip()) for d in docs) #soma o texto de todas as páginas
            if total_chars < MIN_CHARS_UTEIS:
                logger.warning(
                    f"'{path.name}' extraiu só {total_chars} caracteres via PyPDFLoader "
                    f"(provável PDF escaneado/sem camada de texto). Tentando OCR..."
                )
                docs = extrair_via_ocr(path) #descarta o resultado vazio e usa o do OCR

        elif suffix in (".txt", ".md"):
            try:
                loader = TextLoader(str(path), encoding="utf-8") #tenta UTF-8 primeiro, que é o padrão mais comum
                docs = loader.load()
            except UnicodeDecodeError:
                logger.warning(f"Encoding utf-8 falhou em {path.name}, tentando latin-1") #arquivos antigos em português costumam estar em latin-1
                loader = TextLoader(str(path), encoding="latin-1") #latin-1 nunca falha ao decodificar, mas pode gerar caracteres errados se o encoding real for outro
                docs = loader.load()

        elif suffix in (".doc", ".docx"):
            loader = UnstructuredWordDocumentLoader(str(path)) #.docx é lido direto; .doc depende do LibreOffice instalado para conversão
            docs = loader.load()

        else:
            return [] #extensão sem tratamento (não deveria chegar aqui, pois load_documents já filtra)

        for doc in docs:
            doc.metadata["source_file"] = path.name #identifica a origem de cada trecho; permite citar o arquivo na resposta do RAG

        total_chars = sum(len(d.page_content.strip()) for d in docs)
        if total_chars < MIN_CHARS_UTEIS:
            logger.warning(f"'{path.name}' extraiu só {total_chars} caracteres de texto útil. Arquivo ignorado.") #última checagem, vale para todos os formatos e para o resultado do OCR
            return []
        return docs
    except Exception as e:
        logger.error(f"Falha ao carregar {path.name}: {e}") #um arquivo corrompido não deve interromper os demais
        return []

def load_documents():
    #Carrega todos os arquivos suportados de DOCS_DIR e devolve uma lista única de Documents.
    if not DOCS_DIR.exists() or not any(DOCS_DIR.iterdir()):
        logger.error(f"Pasta '{DOCS_DIR}' não existe ou está vazia. Coloque arquivos nela antes de rodar")
        sys.exit(1) #código 1 sinaliza erro para quem chamou o script

    all_docs = [] #lista de (nome_do_arquivo, documentos); guardar o nome permite saber depois quais arquivos deram certo
    files = sorted(f for f in DOCS_DIR.iterdir() if f.is_file() and not f.name.startswith((".", "~$"))) #ordem alfabética deixa a ingestão reproduzível; só arquivos (sem subpastas); ignora ocultos (.DS_Store) e temporários do Word (~$)
    skipped = [] #arquivos com extensão não suportada, só para avisar no final

    for path in files:
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            skipped.append(path.name)
            continue
        docs = load_single_file(path) #[] significa falha ou arquivo sem texto útil
        if docs:
            all_docs.append((path.name, docs))
    if skipped:
        logger.warning(f"{len(skipped)} arquivos com extensão não suportada foram ignorados: {skipped}")

    loaded_files = [name for name, _ in all_docs]
    failed_files = [f.name for f in files if f.suffix.lower() in SUPPORTED_EXTENSIONS and f.name not in loaded_files] #suportados que não chegaram ao resultado: erro de leitura ou sem texto útil
    if failed_files:
        logger.warning(f"{len(failed_files)} arquivo(s) falharam no carregamento: {failed_files}")

    flat_docs = [doc for _, docs in all_docs for doc in docs] #junta os documentos de todos os arquivos em uma lista só
    logger.info(f"{len(loaded_files)} arquivo(s) carregado(s) com sucesso, {len(flat_docs)} documento(s) no total") #um PDF gera vários documentos (um por página)
    return flat_docs

# ---------------------------------------------------------------- chunking

def split_documents(docs):
    #Divide os documentos em chunks de até CHUNK_SIZE caracteres. Os metadados (arquivo, página) são copiados para cada chunk.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""], #tenta quebrar por parágrafo, depois linha, depois palavra e, por último, caractere
    )
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()] #descarta chunks vazios ou só com espaços, que fazem o Ollama falhar ao gerar embeddings
    logger.info(f"{len(docs)} documento(s) -> {len(chunks)} chunk(s) de até {CHUNK_SIZE} caracteres com {CHUNK_OVERLAP} de sobreposição")
    # injeta o nome do arquivo de origem dentro do próprio texto do chunk, antes de embedar.
    # sem isso, dois documentos com texto de corpo parecido (ex: um regulamento "I" e outro "II")
    # geram embeddings quase idênticos, porque o nome do arquivo só ficava na metadata e nunca
    # influenciava o vetor. Com o nome dentro do texto, a busca consegue diferenciar melhor
    # qualquer par de documentos parecidos, não só um caso específico.
    for chunk in chunks:
        nome_arquivo = chunk.metadata.get("source_file", "")
        if nome_arquivo:
            chunk.page_content = f"[Documento: {nome_arquivo}]\n{chunk.page_content}"
    return chunks

# ---------------------------------------------------------------- indexação

def index_chunks(chunks):
    #Gera embeddings dos chunks e grava na coleção do ChromaDB, apagando a coleção anterior.
    if not chunks:
        logger.error("Nenhum chunk para indexar. Encerrando.") #evita apagar o índice existente quando não há nada novo para gravar
        sys.exit(1)

    try:
        ollama.embed(model=EMBED_MODEL, input="teste") #checa servidor e modelo ANTES de apagar a coleção; sem isso, com o Ollama fora do ar o índice antigo seria perdido
    except Exception as e:
        logger.error(f"Ollama indisponível ou modelo '{EMBED_MODEL}' não baixado: {e}. Índice atual mantido.")
        sys.exit(1)

    client = chromadb.PersistentClient(path=PERSIST_DIR) #abre (ou cria) o banco em disco; os dados sobrevivem ao fim do script
    try:
        client.delete_collection(COLLECTION_NAME) #reindexação completa: sem isso, rodar duas vezes duplicaria os chunks
        logger.info(f"Coleção '{COLLECTION_NAME}' existente removida antes de reindexar")
    except Exception:
        logger.info("Nenhuma coleção anterior encontrada, criando do zero") #o chromadb levanta erro se a coleção não existe; é o caso normal na primeira execução
    colecao = client.create_collection(COLLECTION_NAME, metadata={"embed_model": EMBED_MODEL}) #grava qual modelo gerou os vetores; o rag.py recusa consultar com outro modelo

    total = len(chunks)
    indexed = 0
    failed_batches = 0
    for i in range(0, total, BATCH_SIZE): #percorre a lista em passos de BATCH_SIZE
        batch = chunks[i : i + BATCH_SIZE]
        textos = [c.page_content for c in batch]
        try:
            vetores = ollama.embed(model=EMBED_MODEL, input=[DOC_PREFIX + t for t in textos])["embeddings"] #o prefixo vai só para o embedding; o texto gravado (e enviado ao LLM) fica limpo
            colecao.add(
                ids=[f"chunk-{i + j:06d}" for j in range(len(batch))], #ids sequenciais seguem a ordem arquivo -> página -> trecho; o rag.py usa isso para remontar documentos na ordem original
                documents=textos,
                embeddings=vetores,
                metadatas=[c.metadata for c in batch],
            )
            indexed += len(batch)
            logger.info(f"Lote {i // BATCH_SIZE + 1}: {indexed}/{total} chunks indexados")
        except Exception as e:
            logger.error(f"Falha ao indexar lote {i // BATCH_SIZE + 1} (chunks {i}-{i + len(batch)}): {e}") #segue para o próximo lote em vez de perder o trabalho já feito
            failed_batches += 1
    logger.info(f"Indexação concluída: {indexed}/{total} chunks gravados em '{PERSIST_DIR}/'")
    if failed_batches:
        logger.error(f"{failed_batches} lote(s) falharam; o índice está incompleto")
        sys.exit(1) #código 1 para que scripts/CI percebam que a ingestão não foi completa

def main():
    docs = load_documents() #1) lê os arquivos e extrai o texto
    chunks = split_documents(docs) #2) divide o texto em chunks
    index_chunks(chunks) #3) gera embeddings e grava no ChromaDB

if __name__ == "__main__":
    main() #só executa quando rodado direto (python ingest.py), não quando importado
