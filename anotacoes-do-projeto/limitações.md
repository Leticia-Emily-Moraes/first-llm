# Limitação de extração de texto em PDFs com layout de grade/tabela visual

O pipeline de ingestão usa `PyPDFLoader` (biblioteca `pypdf`) para extrair texto de arquivos PDF. Essa ferramenta funciona bem para documentos de texto corrido (contratos, editais, comunicados), mas tem uma limitação conhecida ao lidar com documentos cuja informação está organizada visualmente em colunas e tabelas, como o calendário acadêmico.

## Por que isso acontece

Um PDF não guarda a noção de "tabela" ou "coluna" da forma como um humano enxerga, apenas posições (x, y) de cada bloco de texto na página. Quando o parser extrai o conteúdo, ele geralmente segue uma ordem de leitura aproximada (linha por linha, da esquerda pra direita), mas em um layout com múltiplas colunas lado a lado, como os 12 meses do calendário dispostos em uma grade 6x2, essa ordem se perde: trechos de meses diferentes acabam intercalados ou fora de sequência no texto final.

## Efeito prático

Uma informação como "a semana de provas do 1º semestre" nunca aparece como uma frase coesa no texto extraído. Ela existe, mas fragmentada: o trecho "23 a 28: Semana de Provas N2" (relativo a março) e o trecho "28/05 a 03/06: Semana de Provas N2" (relativo a maio/junho) acabam em chunks diferentes, muitas vezes sem o nome do mês por perto, porque o cabeçalho da coluna ("Março", "Maio") ficou em outro ponto da extração.

## Impacto no RAG

Essa fragmentação prejudica diretamente a etapa de embedding: o modelo gera um vetor a partir do texto do chunk, e um chunk sem contexto claro (datas soltas, sem o mês, sem indicação de que se trata de prova) tende a ficar semanticamente distante de perguntas em linguagem natural como "quando é a semana de provas do 1º semestre?". O problema não está na busca por similaridade nem na lógica do `rag.py`, está na qualidade do texto que chega até o Chroma.

## Soluções possíveis

Esse tipo de limitação é comum em pipelines de RAG que processam PDFs com layout visual complexo (tabelas, formulários, calendários, infográficos). As soluções usuais são:

- Reescrever manualmente o conteúdo crítico em texto corrido antes da ingestão (ex: um `.txt` complementar com as datas chave em prosa).
- Usar uma biblioteca de extração ciente de tabelas, como `pdfplumber` ou `camelot`.
- Aplicar OCR com reconstrução de layout.

Cada uma dessas opções tem seu próprio custo de implementação, fora do escopo do pipeline simples atual.