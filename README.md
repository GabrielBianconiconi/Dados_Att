# Dados_Att

## A1 - Analise de Sentimento

Esta pasta traz o pipeline para responder a etapa A1 do trabalho: medir o
sentimento das Atas do COPOM e dos Relatorios de Estatisticas Monetarias e de
Credito do Banco Central no periodo 2022-2025.

### Como reproduzir

1. Criar o ambiente virtual e instalar as dependencias:
   ```
   python -m venv .venv
   .\.venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```
2. Garantir que os zips do enunciado estao em `data/` e ja foram
   descompactados (estrutura `data/COPOM/COPOM` e `data/Estatisticas/...`).
3. Rodar o script da analise:
   ```
   .\.venv\Scripts\python scripts\a1_sentiment.py --data-dir data --output-dir outputs
   ```

O script extrai o texto dos PDFs com `pdfplumber`, fatia em blocos de 180
palavras (sobreposicao 30) e roda o modelo aberto
`nlptown/bert-base-multilingual-uncased-sentiment`. A pontuacao final de cada
documento e normalizada para o intervalo [-1, +1] a partir das classes de 1 a 5
estrelas reportadas pelo modelo.

### Principais artefatos

- `outputs/sentiment_scores.csv`: pontuacao documento a documento (tipo,
  data, numero de blocos, score normalizado e rating medio em estrelas).
- `outputs/sentiment_timeline.png`: evolucao temporal do sentimento para os
  dois conjuntos.
- `outputs/sentiment_rolling.png`: media movel (janela 3 documentos) para
  reduzir ruido.
- `outputs/sentiment_summary.csv`: estatisticas descritivas por tipo de
  documento.

### Destaques da analise

Com base em `outputs/sentiment_summary.csv`, as Atas do COPOM mostram media
-0.15, com leve piora desde 2024 (media -0.17 em 2024 e -0.21 em 2025). Ainda
assim ha oscilacao suficiente (score maximo +0.11) para identificar ciclos de
tom maior ou menor otimismo, especialmente quando se observa a serie suavizada
em `outputs/sentiment_rolling.png`.

Os Relatorios de Estatisticas exibem scores colados em -1.0 em praticamente
todo o periodo (peso superior a 92% na classe "1 estrela"). Isso indica que o
modelo interpreta o tom altamente descritivo e cheio de termos como
"queda/desaceleracao" como negativo, reduzindo o poder discriminante para prever
variaveis macro. Para utiliza-los em modelos preditivos seria relevante testar
estrategias de ajuste (por exemplo, sumarizacao previa, prompting com modelos
instruidos ou calibracao supervisionada com rotulos do dominio).

Os graficos mostram que as Atas captam mudancas sutis, como a inflexao menos
negativa a partir da reuniao 248 (ago/22) e o mergulho novamente negativo quando
o COPOM pausou cortes em mar/25. Esse comportamento sugere que o sinal extraido
das atas tem maior potencial para alimentar regressoes ou modelos preditivos,
enquanto os relatorios de estatisticas exigem refinamento adicional.
