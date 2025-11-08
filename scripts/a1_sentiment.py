"""Pipeline de análise de sentimento para Atas do COPOM e Relatórios de Estatísticas.

O script percorre os PDFs extraídos do repositório disponibilizado no enunciado,
extrai o texto relevante, fragmenta em blocos manejáveis e roda um modelo aberto
multilíngue (CardiffNLP twitter-xlm-roberta-base-sentiment) para pontuar cada
documento entre -1 (negativo) e +1 (positivo). Os resultados são exportados em CSV
e gráficos com a evolução temporal do sentimento.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Sequence

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pdfplumber
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Pipeline,
    pipeline,
)

# Usa backend não interativo para salvar figuras em ambientes headless.
matplotlib.use("Agg")

MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
STAR_VALUE_MAP = {
    "1 star": (-1.0, 1.0),
    "2 stars": (-0.5, 2.0),
    "3 stars": (0.0, 3.0),
    "4 stars": (0.5, 4.0),
    "5 stars": (1.0, 5.0),
    "1 stars": (-1.0, 1.0),
    "2 star": (-0.5, 2.0),
    "3 star": (0.0, 3.0),
    "4 star": (0.5, 4.0),
    "5 star": (1.0, 5.0),
}
GENERIC_LABEL_MAP = {
    "LABEL_0": (-1.0, 1.0),
    "LABEL_1": (0.0, 3.0),
    "LABEL_2": (1.0, 5.0),
    "negative": (-1.0, 1.0),
    "neutral": (0.0, 3.0),
    "positive": (1.0, 5.0),
}


@dataclass
class Document:
    doc_type: str
    path: Path
    document_date: datetime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Roda análise de sentimento da A1.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Diretório com as pastas COPOM/ e Estatisticas/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Diretório para salvar CSVs e gráficos.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=180,
        help="Quantidade de palavras por bloco antes de enviar ao modelo.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=30,
        help="Overlap (em palavras) entre blocos consecutivos.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=80,
        help="Limite de blocos por documento para manter processamento viável.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Quantidade de blocos processados por batch no pipeline HuggingFace.",
    )
    return parser.parse_args()


def build_inventory(data_dir: Path) -> list[Document]:
    copom_root = data_dir / "COPOM" / "COPOM"
    estat_root = data_dir / "Estatisticas"

    documents: list[Document] = []
    documents.extend(_collect_copom_docs(copom_root))
    documents.extend(_collect_estat_docs(estat_root))
    documents.sort(key=lambda doc: doc.document_date)
    logging.info("Total de documentos carregados: %s", len(documents))
    return documents


def _collect_copom_docs(root: Path) -> list[Document]:
    pattern = re.compile(r"not(\d{4})(\d{2})(\d{2})")
    docs: list[Document] = []
    for pdf_path in sorted(root.rglob("*.pdf")):
        match = pattern.search(pdf_path.name)
        if not match:
            logging.warning("Não consegui extrair data de %s", pdf_path)
            continue
        year, month, day = map(int, match.groups())
        docs.append(
            Document(
                doc_type="COPOM",
                path=pdf_path,
                document_date=datetime(year, month, day),
            )
        )
    return docs


def _collect_estat_docs(root: Path) -> list[Document]:
    pattern = re.compile(r"(\d{4})(\d{2})_")
    docs: list[Document] = []
    for pdf_path in sorted(root.rglob("*.pdf")):
        match = pattern.search(pdf_path.name)
        if not match:
            logging.warning("Não consegui extrair data de %s", pdf_path)
            continue
        year, month = map(int, match.groups())
        docs.append(
            Document(
                doc_type="Estatisticas",
                path=pdf_path,
                document_date=datetime(year, month, 1),
            )
        )
    return docs


def extract_pdf_text(pdf_path: Path) -> str:
    with pdfplumber.open(pdf_path) as pdf:
        pages = []
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages.append(text)
    return "\n".join(pages)


def chunk_text(
    text: str,
    chunk_words: int,
    overlap_words: int,
    max_chunks: int,
) -> list[str]:
    tokens = text.split()
    if not tokens:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(tokens) and len(chunks) < max_chunks:
        end = min(len(tokens), start + chunk_words)
        chunk = " ".join(tokens[start:end])
        chunks.append(chunk)
        if end == len(tokens):
            break
        start = max(0, end - overlap_words)
    return chunks


def load_sentiment_pipeline() -> Pipeline:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    return pipeline(
        "sentiment-analysis",
        model=model,
        tokenizer=tokenizer,
        truncation=True,
    )


def score_chunks(
    pipe: Pipeline,
    chunks: Sequence[str],
    batch_size: int,
) -> list[dict]:
    outputs: list[dict] = []
    for start in range(0, len(chunks), batch_size):
        batch = list(chunks[start : start + batch_size])
        outputs.extend(pipe(batch, truncation=True))
    return outputs


def aggregate_sentiment(chunk_outputs: Sequence[dict]) -> tuple[float, float, dict]:
    if not chunk_outputs:
        return 0.0, 3.0, {}
    sentiment_sum = 0.0
    star_sum = 0.0
    weight_total = 0.0
    label_weights: dict[str, float] = {}

    for out in chunk_outputs:
        label = out["label"]
        score = out["score"]
        sentiment_value, star_value = label_to_values(label)
        label_weights[label] = label_weights.get(label, 0.0) + score
        sentiment_sum += sentiment_value * score
        star_sum += star_value * score
        weight_total += score

    if weight_total == 0:
        return 0.0, 3.0, label_weights
    return sentiment_sum / weight_total, star_sum / weight_total, label_weights


def label_to_values(label: str) -> tuple[float, float]:
    if label in STAR_VALUE_MAP:
        return STAR_VALUE_MAP[label]
    if label in GENERIC_LABEL_MAP:
        return GENERIC_LABEL_MAP[label]
    return 0.0, 3.0


def plot_timeseries(df: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for doc_type, group in df.groupby("doc_type"):
        group = group.sort_values("document_date")
        ax.plot(
            group["document_date"],
            group["sentiment_score"],
            marker="o",
            label=doc_type,
        )
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_title("Sentimento por documento")
    ax.set_ylabel("Pontuação (-1 a +1)")
    ax.legend()
    ax.grid(alpha=0.3)
    output_path = output_dir / "sentiment_timeline.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    # Rolling médio (3 documentos por tipo) para suavizar ruído.
    fig, ax = plt.subplots(figsize=(10, 5))
    for doc_type, group in df.groupby("doc_type"):
        group = group.sort_values("document_date").copy()
        group["rolling_mean"] = group["sentiment_score"].rolling(window=3).mean()
        ax.plot(group["document_date"], group["rolling_mean"], label=f"{doc_type} (média móvel)")
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_title("Média móvel (3 documentos)")
    ax.set_ylabel("Pontuação suavizada")
    ax.legend()
    ax.grid(alpha=0.3)
    output_path = output_dir / "sentiment_rolling.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    documents = build_inventory(args.data_dir)
    if not documents:
        raise SystemExit("Nenhum documento encontrado. Verifique --data-dir.")

    sentiment_pipe = load_sentiment_pipeline()
    results = []

    for doc in tqdm(documents, desc="Processando documentos"):
        text = extract_pdf_text(doc.path)
        chunks = chunk_text(
            text=text,
            chunk_words=args.chunk_size,
            overlap_words=args.chunk_overlap,
            max_chunks=args.max_chunks,
        )
        chunk_outputs = score_chunks(sentiment_pipe, chunks, args.batch_size)
        sentiment_score, star_score, label_weights = aggregate_sentiment(chunk_outputs)

        results.append(
            {
                "doc_type": doc.doc_type,
                "file_name": doc.path.name,
                "file_path": str(doc.path),
                "document_date": doc.document_date,
                "num_chunks": len(chunks),
                "sentiment_score": sentiment_score,
                "avg_star_rating": star_score,
                "weight_1_star": label_weights.get("1 star", 0.0)
                + label_weights.get("1 stars", 0.0),
                "weight_2_stars": label_weights.get("2 stars", 0.0)
                + label_weights.get("2 star", 0.0),
                "weight_3_stars": label_weights.get("3 stars", 0.0)
                + label_weights.get("3 star", 0.0)
                + label_weights.get("neutral", 0.0)
                + label_weights.get("LABEL_1", 0.0),
                "weight_4_stars": label_weights.get("4 stars", 0.0)
                + label_weights.get("4 star", 0.0),
                "weight_5_stars": label_weights.get("5 stars", 0.0)
                + label_weights.get("5 star", 0.0)
                + label_weights.get("positive", 0.0)
                + label_weights.get("LABEL_2", 0.0),
                "weight_neg_labels": label_weights.get("negative", 0.0)
                + label_weights.get("LABEL_0", 0.0),
            }
        )

    df = pd.DataFrame(results)
    df.sort_values("document_date", inplace=True)

    csv_path = output_dir / "sentiment_scores.csv"
    df.to_csv(csv_path, index=False)
    logging.info("Resultados salvos em %s", csv_path)

    plot_timeseries(df, output_dir)

    stats_path = output_dir / "sentiment_summary.csv"
    summary = (
        df.groupby("doc_type")["sentiment_score"]
        .describe()
        .rename(columns={"std": "std_dev"})
    )
    summary.to_csv(stats_path)
    logging.info("Resumo estatístico salvo em %s", stats_path)


if __name__ == "__main__":
    main()
