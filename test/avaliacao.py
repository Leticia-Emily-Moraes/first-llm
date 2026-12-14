# Avaliação da busca: para cada pergunta, confere se o arquivo que tem a resposta chega ao contexto.
# Serve para comparar mudanças (modelo de embedding, busca híbrida, tamanho de chunk) com números,
# em vez de no olho. Uso: python test/avaliacao.py            -> só a busca (rápido)
#                         python test/avaliacao.py --responder -> também pede a resposta ao LLM (lento)
import sys
import contextlib
import io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) #permite importar o rag.py da pasta de cima
import rag

# (pergunta, arquivos onde a resposta está; basta um deles aparecer)
PERGUNTAS = [
    ("quantas vagas tem para cada disciplina de eletiva?", {"ELETIVAS I.PDF", "ELETIVAS II.PDF"}),
    ("quem pode fazer a materia de agronegocio?", {"ELETIVAS I.PDF"}),
    ("quais eletivas II serão oferecidas?", {"ELETIVAS II.PDF"}),
    ("quais foram os alunos selecionados para o projeto A Inteligência Artificial e as relações de ensino-aprendizagem?",
     {"DIVULGAÇÃO DO RESULTADO DO EDITAL DE INICIAÇÃO CIENTÍFICA DO GRUPO DE PESQUISA - 01.2026.PDF"}),
    ("como solicitar exercício domiciliar?", {"COMUNICADO - EXERCÍCIO DOMICILIAR.PDF"}),
    ("em quanto tempo recebo um atestado comum?", {"COMUNICADO - DOCUMENTOS.PDF"}),
    ("qual o período de rematrícula de engenharia de computação?", {"EDITAL DE REMATRÍCULA 1º2027 CORRETO.PDF"}),
    ("quem é o monitor de termodinâmica e qual o horário?", {"HORÁRIO MONITORIA 2º2026.PDF"}),
    ("posso pedir dispensa de disciplina cursada em pós-graduação?", {"REGULAMENTO DE DISPENSA DE DISCIPLINA.PDF"}),
    ("quando é a prova substitutiva de banco de dados?", {"SUBSTITUTIVAS 2 SEM. 26 - COMUNICADO FINAL  EC.PDF"}),
    ("o que são atividades complementares?", {"REGULAMENTO DE ATIVIDADE COMPLEMENTAR.PDF"}),
    ("qual é a data da semana de provas do 1º semestre?", {"CALENDÁRIO - FACULDADE - GRADUAÇÃO_2026.PDF"}),
]

def posicao(arquivos_resultado, esperados):
    #Posição (1-based) do primeiro chunk de um arquivo esperado; None se não apareceu.
    for i, sf in enumerate(arquivos_resultado, start=1):
        if sf in esperados:
            return i
    return None

def avaliar(responder=False):
    print(f"Modelo de embedding: {rag.EMBED_MODEL}\n")
    acertos = {"vetor": 0, "hibrida": 0}
    for pergunta, esperados in PERGUNTAS:
        linha = []
        for modo, hibrida in (("vetor", False), ("hibrida", True)):
            r = rag.buscar(pergunta, hibrida=hibrida)
            pos = posicao([m.get("source_file") for m in r["metadatas"][0]], esperados)
            acertos[modo] += pos is not None
            linha.append(f"{modo}: {'pos ' + str(pos) if pos else 'FALHOU':<8}")
        contexto = rag.buscar_expandido(pergunta)
        n_chunks = sum(1 for sf, _ in contexto if sf in esperados)
        linha.append(f"chunks no contexto: {n_chunks:<2}") #quantos trechos do arquivo certo o LLM vai receber (mais de um = documento expandido ou vários chunks no top-k)
        print(f"{' | '.join(linha)} | {pergunta}")
        if responder:
            with contextlib.redirect_stdout(io.StringIO()): #o responder imprime o prompt inteiro; aqui só interessa a resposta
                resposta = rag.responder(pergunta)
            print(f"    -> {resposta.strip()[:800]}")
    total = len(PERGUNTAS)
    print(f"\nArquivo certo no top-{rag.N_RESULTADOS}: só vetor {acertos['vetor']}/{total} | híbrida {acertos['hibrida']}/{total}")

if __name__ == "__main__":
    avaliar(responder="--responder" in sys.argv)
