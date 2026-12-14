# Comparação de modelos de geração (LLM)

Teste feito em 12 e 13/12/2026 para ver se um LLM maior resolveria as perguntas que o `llama3.1:8b` errava, principalmente "quem pode fazer a matéria de agronegócio?".

Conclusão: só o `qwen2.5:14b` melhorou de verdade, mas ele não cabe bem num Mac com 16 GB de RAM. O `qwen2.5:7b` empatou com o `llama3.1:8b`. O projeto voltou para o `llama3.1:8b` e os dois modelos qwen foram removidos.

## Como foi o teste

- Busca igual para os três modelos: embedding `bge-m3`, busca híbrida (vetor + BM25), expansão de documentos pequenos. Ou seja, todos receberam exatamente o mesmo contexto.
- Mesmo prompt de sistema, `temperature = 0` e `num_ctx = 16384`.
- 12 perguntas do `test/avaliacao.py`, rodadas com `--responder`.
- Nas rodadas do `llama3.1:8b` e do `qwen2.5:14b`, o script cortava cada resposta em 300 caracteres; na do `qwen2.5:7b`, em 800. Respostas cortadas antes do ponto decisivo estão marcadas como "cortada".
- A correção foi manual, comparando com o texto dos documentos.
- Na busca, o arquivo certo apareceu nos 12 primeiros resultados nas 12 perguntas. Então os erros abaixo são da geração, não da busca.

Legenda: ✔ certo · ◐ parcial · ✘ errado ou "Não encontrei" quando a resposta estava no contexto

## Resultado por pergunta

| # | Pergunta | Resposta certa (nos documentos) | llama3.1:8b | qwen2.5:7b | qwen2.5:14b |
|---|---|---|---|---|---|
| 1 | Quantas vagas tem para cada disciplina de eletiva? | 10 vagas por curso (EAL, EC, ECA, ADM) | ✔ | ✔ | ✔ |
| 2 | Quem pode fazer a matéria de agronegócio? | É uma Eletiva I: turmas do 3º período, todos os cursos | ✘ "Não encontrei" | ✘ "Não encontrei" | ◐ disse "qualquer aluno de…" (cortada, não dá para saber se citou o 3º período) |
| 3 | Quais eletivas II serão oferecidas? | 5 disciplinas (Inovação social, Ambientes inteligentes, Neurociências, Lideranças, Libras) | cortada após a 3ª | ✘ listou só 3 | ◐ listou 3 e foi cortada na 4ª |
| 4 | Alunos selecionados no projeto de IA | Vinicius Yamaguti Augusto e Víctor Oliveira Malvão | ◐ separou "Augusto" como um 3º aluno | ✔ com RA | ✔ com RA |
| 5 | Como solicitar exercício domiciliar? | Pelo Portal do Aluno | ✔ | ✔ | ✔ |
| 6 | Em quanto tempo recebo um atestado comum? | Até 20 minutos | ✔ | ✔ | ✔ |
| 7 | Período de rematrícula de Eng. de Computação | 31/10 a 07/11/2026 | ✘ "Não encontrei" | ✘ "10 a 31/10" | ✔ |
| 8 | Monitor de termodinâmica e horário | Bianca Gonçalves Silva, 13h–15h, sala 76 | ✘ inventou "Marco Conti, 9h45" | ✔ | ✔ |
| 9 | Posso pedir dispensa de disciplina cursada em pós? | Não (Art. 3º) | ✔ | ✘ "Não encontrei" | ✔ |
| 10 | Quando é a substitutiva de banco de dados? | Banco de Dados: 02/dez 19h15, sala 76 (Banco de Dados II: 03/dez, Moodle) | ✘ "30/11 a 03/12" | ✘ "Não encontrei" | ◐ deu só a de Banco de Dados II |
| 11 | O que são atividades complementares? | Definição do Art. 2º | ✔ | ✔ | ✔ |
| 12 | Semana de provas do 1º semestre | 28/05 a 03/06 (N2) | ✘ "última semana de fevereiro" | ✘ "23/02 a 23/05" | ✘ "23/05 a 28/05" |

## Resumo

| | llama3.1:8b | qwen2.5:7b | qwen2.5:14b |
|---|---|---|---|
| Certas (✔) | 5 | 6 | 8 |
| Parciais (◐) | 1 | 0 | 3 |
| Erradas (✘) | 5 | 6 | 1 |
| Cortadas sem dar para avaliar | 1 | 0 | 0 |
| Tamanho em disco | 4,9 GB | 4,7 GB | 9,0 GB |
| Memória em uso (`ollama ps`) | não medido | 5,5 GB, 100% GPU | 12 GB, 9% na CPU |
| Tempo das 12 perguntas | não medido | ~3 min (~16 s/pergunta) | ~10,5 min (~50 s/pergunta) |
| Inventou dado que não estava no contexto | sim (monitor, datas) | sim (datas) | só na pergunta 12 |

## O que cada modelo mostrou

**llama3.1:8b**
- Recusa demais: respondeu "Não encontrei" em perguntas com a resposta no contexto (agronegócio, rematrícula).
- Quando responde errado, tende a inventar (monitor de termodinâmica, data da substitutiva).
- Leu mal o nome de um aluno quebrado em duas linhas no PDF.

**qwen2.5:7b**
- Mais detalhado: cita o documento de onde tirou a informação e inclui RA, sala, telefone.
- Também recusa demais (dispensa, substitutiva, agronegócio).
- Errou a leitura de tabela na rematrícula: o cronograma tem uma coluna de datas por curso, e ele pegou a coluna errada.
- Na prática, empata com o llama: acerta umas, erra outras.

**qwen2.5:14b**
- O único que acertou rematrícula, monitor e alunos do projeto ao mesmo tempo, e o único que tentou responder agronegócio.
- Errou só a semana de provas, que é um problema de extração do calendário (ver `limitações.md`), não do modelo.
- Ocupa ~12 GB: 9 GB de pesos mais ~3 GB de cache para os 16 mil tokens de contexto. Num Mac de 16 GB o sistema passou a usar swap (chegou a 19,8 GB), e cada pergunta levou ~50 s.

## Por que agronegócio continua falhando

A busca já traz o `ELETIVAS I.PDF` inteiro (8 trechos) para o contexto. Mesmo com só esse documento no contexto, o `llama3.1:8b` respondeu "Não encontrei". O problema é de raciocínio: a resposta exige ligar dois trechos do mesmo documento. Um diz que "Agronegócio" é a disciplina 4 da lista; outro diz que Eletivas I são "exclusivamente para as turmas de 3º período". Modelos de 7–8B não fazem essa ligação com o prompt atual.

## Decisão

- **Modelo de geração:** de volta ao `llama3.1:8b` (`OLLAMA_LLM_MODEL` no `.env`).
- **Removidos do Ollama:** `qwen2.5:7b` e `qwen2.5:14b`.
- **Mantidos:** `bge-m3` (embedding em uso; o índice foi gerado com ele) e `nomic-embed-text` (já existia antes do teste).

## Se for retomar

- **Rodar o `qwen2.5:14b` em menos memória:** usar `num_ctx = 8192` (os prompts atuais têm ~6 mil tokens) e cache de contexto comprimido (`OLLAMA_KV_CACHE_TYPE=q8_0`). Deve ficar em ~10 GB; ainda apertado em 16 GB.
- **Corrigir antes a pergunta 12:** nenhum modelo resolve enquanto o calendário for extraído fora de ordem.
- **Para repetir a comparação:** rodar `OLLAMA_LLM_MODEL=<modelo> python test/avaliacao.py --responder`. O corte agora é de 800 caracteres.
