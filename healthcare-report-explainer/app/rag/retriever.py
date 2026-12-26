"""FAISS + TF-IDF + Medical Alias Hybrid Retriever over curated trusted references."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np

from app.config import settings
from app.models import ReferenceChunk


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "can", "may", "your", "you",
}


class LightweightTfidfVectorizer:
    """Fast, zero-overhead unigram/bigram sublinear TF-IDF vectorizer backed by NumPy."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray = np.array([], dtype=np.float32)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP_WORDS]
        bigrams = [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        return tokens + bigrams

    def fit_transform(self, docs: list[str]) -> np.ndarray:
        tokenized = [self._tokenize(d) for d in docs]
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))

        self.vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        n_docs = len(docs)
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for term, idx in self.vocab.items():
            self.idf[idx] = math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0

        return self.transform(docs, _pretokenized=tokenized)

    def transform(self, docs: list[str], _pretokenized: list[list[str]] | None = None) -> np.ndarray:
        tokenized = _pretokenized if _pretokenized is not None else [self._tokenize(d) for d in docs]
        mat = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for row_idx, toks in enumerate(tokenized):
            counts = Counter(toks)
            for term, cnt in counts.items():
                col_idx = self.vocab.get(term)
                if col_idx is not None:
                    tf = 1.0 + math.log(cnt)
                    mat[row_idx, col_idx] = tf * self.idf[col_idx]
        return mat


class TrustedMedicalRAG:
    """Indexes trusted medical reference markdown documents into a FAISS vector index."""

    def __init__(self, references_dir: Path | None = None) -> None:
        self.references_dir = references_dir or settings.references_dir
        self.chunks: list[ReferenceChunk] = []
        self._vectorizer: LightweightTfidfVectorizer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._load_and_index()

    def _parse_reference_file(self, path: Path) -> list[ReferenceChunk]:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()

        source_name = path.stem.replace("_", " ").title()
        authority = "Clinical Reference"
        reference_url = ""
        last_reviewed = ""

        # Parse document-level metadata above the first ## section
        header_lines: list[str] = []
        body_start = 0
        for idx, line in enumerate(lines):
            if line.startswith("## "):
                body_start = idx
                break
            header_lines.append(line)

        for hl in header_lines:
            if hl.startswith("Source:"):
                source_name = hl.split(":", 1)[1].strip()
            elif hl.startswith("Authority:"):
                authority = hl.split(":", 1)[1].strip()
            elif hl.startswith("Reference URL:"):
                reference_url = hl.split(":", 1)[1].strip()
            elif hl.startswith("Last Reviewed:"):
                last_reviewed = hl.split(":", 1)[1].strip()

        # Split into ## sections
        sections: list[tuple[str, str]] = []
        current_title = ""
        current_body: list[str] = []

        for line in lines[body_start:]:
            if line.startswith("## "):
                if current_title and current_body:
                    sections.append((current_title, "\n".join(current_body).strip()))
                current_title = line[3:].strip()
                current_body = []
            else:
                current_body.append(line)

        if current_title and current_body:
            sections.append((current_title, "\n".join(current_body).strip()))

        parsed_chunks: list[ReferenceChunk] = []
        for idx, (sec_title, sec_body) in enumerate(sections, start=1):
            aliases: list[str] = []
            typical_range = ""
            for b_line in sec_body.splitlines():
                if b_line.startswith("Aliases:"):
                    raw_aliases = b_line.split(":", 1)[1]
                    aliases = [a.strip() for a in raw_aliases.split(",") if a.strip()]
                elif b_line.startswith("Typical Adult Reference Range:"):
                    typical_range = b_line.split(":", 1)[1].strip()

            chunk_id = f"{path.stem}#{idx:02d}"
            parsed_chunks.append(
                ReferenceChunk(
                    chunk_id=chunk_id,
                    source_file=path.name,
                    source_name=source_name,
                    authority=authority,
                    reference_url=reference_url,
                    last_reviewed=last_reviewed,
                    section_title=sec_title,
                    aliases=aliases,
                    typical_range=typical_range,
                    content=sec_body,
                    score=0.0,
                )
            )
        return parsed_chunks

    def _load_and_index(self) -> None:
        if not self.references_dir.exists():
            raise FileNotFoundError(f"Trusted references directory not found: {self.references_dir}")

        for md_file in sorted(self.references_dir.glob("*.md")):
            self.chunks.extend(self._parse_reference_file(md_file))

        if not self.chunks:
            raise ValueError(f"No reference chunks loaded from {self.references_dir}")

        corpus = [
            f"{c.section_title}\n{' '.join(c.aliases)}\n{c.source_name}\n{c.content}"
            for c in self.chunks
        ]
        self._vectorizer = LightweightTfidfVectorizer()
        matrix = self._vectorizer.fit_transform(corpus)
        faiss.normalize_L2(matrix)

        dim = matrix.shape[1]
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(matrix)

    def retrieve(self, query: str, top_k: int | None = None, filter_file: str | None = None) -> list[ReferenceChunk]:
        """Retrieve top-k trusted reference chunks using FAISS cosine similarity + alias boost."""
        if not query.strip() or self._vectorizer is None or self._index is None:
            return []

        k = top_k or settings.rag_top_k
        q_vec = self._vectorizer.transform([query])
        faiss.normalize_L2(q_vec)

        search_k = len(self.chunks)
        scores, indices = self._index.search(q_vec, search_k)

        query_lower = query.lower()
        query_tokens = set(re.findall(r"[a-z0-9]+", query_lower))

        ranked: list[ReferenceChunk] = []
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk = self.chunks[int(idx)]
            if filter_file and chunk.source_file != filter_file:
                continue

            boost = 0.0
            title_lower = chunk.section_title.lower()
            if title_lower in query_lower or query_lower in title_lower:
                boost += 0.45

            for alias in chunk.aliases:
                al = alias.lower()
                if re.search(rf"\b{re.escape(al)}\b", query_lower):
                    boost += 0.40
                    break
                elif len(al) >= 4 and al in query_tokens:
                    boost += 0.25
                    break

            combined_score = float(raw_score) + boost
            if combined_score <= 0.02 and boost == 0.0:
                continue

            ranked.append(chunk.model_copy(update={"score": round(combined_score, 4)}))

        ranked.sort(key=lambda c: c.score, reverse=True)
        return ranked[:k]

    def retrieve_for_biomarker(self, canonical_name: str, raw_name: str = "", top_k: int = 2) -> list[ReferenceChunk]:
        """Targeted retrieval for a specific lab biomarker."""
        query = f"{canonical_name} {raw_name}".strip()
        # Prefer non-escalation guide chunks first for explanation, unless nothing else matches
        primary = [
            c
            for c in self.retrieve(query, top_k=top_k + 3)
            if c.source_file != "clinical_escalation_guidelines.md"
        ]
        if primary:
            return primary[:top_k]
        return self.retrieve(query, top_k=top_k)

    def retrieve_escalation_guidance(self, query: str, top_k: int = 3) -> list[ReferenceChunk]:
        """Retrieve clinical escalation and doctor-consultation criteria for Agent 2."""
        escalation_hits = self.retrieve(
            query,
            top_k=2,
            filter_file="clinical_escalation_guidelines.md",
        )
        biomarker_hits = [
            c
            for c in self.retrieve(query, top_k=top_k)
            if c.source_file != "clinical_escalation_guidelines.md"
        ]
        seen_ids: set[str] = set()
        merged: list[ReferenceChunk] = []
        for chunk in escalation_hits + biomarker_hits:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                merged.append(chunk)
        return merged[:top_k]

    def list_references(self) -> list[dict]:
        """Summarize indexed trusted reference documents."""
        by_file: dict[str, dict] = {}
        for chunk in self.chunks:
            entry = by_file.setdefault(
                chunk.source_file,
                {
                    "source_file": chunk.source_file,
                    "source_name": chunk.source_name,
                    "authority": chunk.authority,
                    "reference_url": chunk.reference_url,
                    "last_reviewed": chunk.last_reviewed,
                    "sections": [],
                },
            )
            entry["sections"].append(chunk.section_title)
        return list(by_file.values())


@lru_cache(maxsize=1)
def get_rag_engine() -> TrustedMedicalRAG:
    """Return singleton RAG engine instance."""
    return TrustedMedicalRAG()
