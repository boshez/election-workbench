"""The document library: load files, split them into chunks, index them, search them.

Search is hybrid. A vector search finds passages with the same meaning; a BM25
keyword search finds exact terms such as "Resolution No. 10727" that embeddings
blur. The two rankings are merged with reciprocal rank fusion (RRF).

Everything runs locally. The default embedding model (BAAI/bge-small-en-v1.5
through fastembed) downloads once, about 70 MB, and documents never leave the
machine to be indexed. Only the excerpts chosen for an answer are sent to the
chat model, and only when you ask a question.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
LIBRARY_DIR = ROOT / "data" / "library"
INDEX_DIR = ROOT / "data" / "index"
CATALOG_NAME = "catalog.csv"
CATALOG_COLUMNS = ["file", "title", "country", "year", "doc_type", "source_url", "notes"]
SUPPORTED = {".pdf", ".md", ".txt"}
DEFAULT_EMBEDDINGS = "fastembed:BAAI/bge-small-en-v1.5"
COLLECTION = "library"
CHUNK_SIZE, CHUNK_OVERLAP = 1200, 150
RRF_K = 60  # the usual constant; larger values flatten the rank weights

_TOKEN = re.compile(r"[a-z0-9]+")

warnings.filterwarnings("ignore", message="legacy embedding function config")


# ------------------------------------------------------------------ embeddings

class FastEmbedLocal(Embeddings):
    """LangChain embeddings backed by fastembed, which runs ONNX models on the CPU.

    Written here instead of importing langchain-community, which is being sunset.
    Documents and queries go through fastembed's passage_embed and query_embed,
    which add whatever prefixes the model expects.
    """

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding
        try:
            self._model = TextEmbedding(model_name=model_name)
        except Exception as error:  # the first run downloads the model
            raise RuntimeError(
                f"Could not load the embedding model {model_name!r}. The first run downloads it "
                "(about 70 MB), so check your internet connection and try again.") from error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def make_embeddings(spec: str = DEFAULT_EMBEDDINGS) -> Embeddings:
    """'fastembed:<model>' for real use, 'fake' for tests (no meaning, keyword search only)."""
    if spec == "fake":
        from langchain_core.embeddings import DeterministicFakeEmbedding
        return DeterministicFakeEmbedding(size=64)
    kind, _, model = spec.partition(":")
    if kind == "fastembed" and model:
        return FastEmbedLocal(model)
    raise ValueError(f"Unknown embeddings spec {spec!r}. Use 'fastembed:<model>' or 'fake'.")


# --------------------------------------------------------------------- catalog

def read_catalog(library_dir: Path) -> dict[str, dict]:
    path = library_dir / CATALOG_NAME
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["file"].strip(): row for row in csv.DictReader(handle) if row.get("file")}


def write_catalog_template(library_dir: Path, files: list[Path], existing: dict[str, dict]) -> Path:
    """Add a blank row for every file not yet in the catalog. Never overwrites filled rows."""
    path = library_dir / CATALOG_NAME
    rows = list(existing.values())
    for file in files:
        if file.name not in existing:
            rows.append({"file": file.name, "title": file.stem.replace("_", " "), "country": "",
                         "year": "", "doc_type": "", "source_url": "", "notes": ""})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATALOG_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["file"].lower()))
    return path


COUNTRY_FLAG = "country_"  # one True flag per country, e.g. country_PH


def parse_countries(text: str | None) -> list[str]:
    """'PH; pk' or 'PH,PK' -> ['PH', 'PK']. A document can cover several countries."""
    return sorted({part.strip().upper() for part in re.split(r"[;,]", text or "") if part.strip()})


def _metadata(file: Path, entry: dict | None, checksum: str) -> dict:
    entry = entry or {}
    year = str(entry.get("year", "")).strip()
    countries = parse_countries(entry.get("country"))
    return {
        "file": file.name,
        "title": (entry.get("title") or file.stem).strip(),
        "country": ";".join(countries),  # for display; filters use the flags below
        **{f"{COUNTRY_FLAG}{code}": True for code in countries},
        "year": int(year) if year.isdigit() else 0,  # 0 = unknown; Chroma cannot store None
        "doc_type": (entry.get("doc_type") or "").strip().lower(),
        "source_url": (entry.get("source_url") or "").strip(),
        "file_sha256": checksum,
    }


# ---------------------------------------------------------------- load + chunk

def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_pages(path: Path) -> list[tuple[int, str]]:
    """(page number, text) pairs. Text files are one page, numbered 0 (no page)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, start=1)]
    return [(0, path.read_text(encoding="utf-8", errors="replace"))]


# "headings": Markdown is split at its headings first, and every chunk starts with its
#   section path, e.g. "[Guide > Step 1: Decide what you are testing against]". A heading
#   then stays attached to the text it introduces instead of landing in the chunk before.
# "plain": fixed-size chunks only (the original behaviour), kept for comparison.
# Bump a version when its output changes, so the next ingest re-splits every file.
CHUNKER_VERSIONS = {"headings": "headings-1", "plain": "plain-1"}
DEFAULT_CHUNKER = "headings"
_HEADINGS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """(section path, section text) pairs; the path joins the headings with ' > '."""
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    pieces = MarkdownHeaderTextSplitter(headers_to_split_on=_HEADINGS, strip_headers=True).split_text(text)
    return [(" > ".join(p.metadata[k] for k in ("h1", "h2", "h3") if k in p.metadata), p.page_content)
            for p in pieces if p.page_content.strip()]


def chunk_file(path: Path, metadata: dict, chunker: str = DEFAULT_CHUNKER) -> tuple[list[Document], int]:
    """Split a file into chunks with stable ids. Returns (chunks, pages without text)."""
    if chunker not in CHUNKER_VERSIONS:
        raise ValueError(f"chunker must be one of {list(CHUNKER_VERSIONS)}")
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              add_start_index=True)
    chunks, empty_pages = [], 0
    for page, text in load_pages(path):
        if not text.strip():
            empty_pages += 1
            continue
        use_headings = chunker == "headings" and path.suffix.lower() == ".md"
        sections = markdown_sections(text) if use_headings else [("", text)]
        for number, (section, body) in enumerate(sections):
            for piece in splitter.create_documents([body], metadatas=[{**metadata, "page": page}]):
                start = piece.metadata.pop("start_index", 0)
                if section:
                    piece.page_content = f"[{section}]\n{piece.page_content}"
                    piece.metadata["section"] = section
                piece.metadata["chunker"] = CHUNKER_VERSIONS[chunker]
                piece.metadata["chunk_id"] = f"{metadata['file_sha256'][:12]}:{page}:{number}:{start}"
                chunks.append(piece)
    return chunks, empty_pages


# ----------------------------------------------------------------------- index

@dataclass
class Hit:
    rank: int
    chunk_id: str
    text: str
    metadata: dict
    vector_score: float | None = None
    keyword_score: float | None = None
    fused_score: float = 0.0

    def label(self) -> str:
        page = self.metadata.get("page", 0)
        title = self.metadata.get("title", "?")
        section = (self.metadata.get("section") or "").split(" > ")[-1]
        return title + (f", p. {page}" if page else "") + (
            f", section \"{section}\"" if section and section != title else "")


@dataclass
class IngestReport:
    rows: list[dict] = field(default_factory=list)

    def add(self, file: str, status: str, chunks: int = 0, note: str = "") -> None:
        self.rows.append({"file": file, "status": status, "chunks": chunks, "note": note})


def build_where(country: str | None = None, doc_type: str | None = None,
                year_from: int | None = None, year_to: int | None = None) -> dict | None:
    conditions: list[dict] = []
    if country:
        conditions.append({f"{COUNTRY_FLAG}{country.strip().upper()}": True})
    if doc_type:
        conditions.append({"doc_type": doc_type.strip().lower()})
    if year_from is not None:
        conditions.append({"year": {"$gte": int(year_from)}})
    if year_to is not None:
        conditions.append({"year": {"$lte": int(year_to)}})
    if not conditions:
        return None
    return conditions[0] if len(conditions) == 1 else {"$and": conditions}


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Library:
    def __init__(self, index_dir: Path = INDEX_DIR, embeddings: str = DEFAULT_EMBEDDINGS,
                 chunker: str = DEFAULT_CHUNKER):
        if chunker not in CHUNKER_VERSIONS:
            raise ValueError(f"chunker must be one of {list(CHUNKER_VERSIONS)}")
        self.chunker = chunker
        from langchain_chroma import Chroma

        index_dir.mkdir(parents=True, exist_ok=True)
        info_path = index_dir / "index_info.json"
        if info_path.exists():
            built_with = json.loads(info_path.read_text())["embeddings"]
            if built_with != embeddings:
                raise RuntimeError(
                    f"This index was built with {built_with!r}, not {embeddings!r}. "
                    f"Use the same embeddings, or delete {index_dir} and ingest again.")
        else:
            info_path.write_text(json.dumps({"embeddings": embeddings}))
        self.embeddings_spec = embeddings
        self.store = Chroma(collection_name=COLLECTION, embedding_function=make_embeddings(embeddings),
                            persist_directory=str(index_dir),
                            collection_configuration={"hnsw": {"space": "cosine"}})
        self._bm25_cache: dict[str, tuple] = {}

    # ---- ingest

    def indexed_files(self) -> dict[str, tuple[str, str | None]]:
        """file name -> (sha256 of the indexed version, chunker version that split it)."""
        got = self.store.get(include=["metadatas"])
        return {m["file"]: (m["file_sha256"], m.get("chunker")) for m in got["metadatas"]}

    def ingest(self, library_dir: Path = LIBRARY_DIR) -> IngestReport:
        report = IngestReport()
        library_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in library_dir.iterdir()
                       if p.is_file() and p.name != CATALOG_NAME and not p.name.startswith("."))
        catalog = read_catalog(library_dir)
        indexed = self.indexed_files()

        for path in files:
            if path.suffix.lower() not in SUPPORTED:
                report.add(path.name, "skipped", note=f"{path.suffix} is not supported (use PDF, MD or TXT)")
                continue
            checksum = file_sha256(path)
            version = CHUNKER_VERSIONS[self.chunker]
            if indexed.get(path.name) == (checksum, version):
                report.add(path.name, "unchanged")
                continue
            resplit = path.name in indexed and indexed[path.name][0] == checksum
            chunks, empty_pages = chunk_file(path, _metadata(path, catalog.get(path.name), checksum),
                                             self.chunker)
            if path.name in indexed:
                self.store.delete(where={"file": path.name})
            if not chunks:
                report.add(path.name, "no text", note="scanned PDF? it needs OCR first")
                continue
            self.store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
            note = f"{empty_pages} page(s) had no text (scanned?)" if empty_pages else ""
            if path.name not in catalog:
                note = (note + "; " if note else "") + "not in catalog.csv: no country/year filters"
            if resplit:
                note = (note + "; " if note else "") + f"same file, re-split with {version}"
            report.add(path.name, "replaced" if path.name in indexed else "added", len(chunks), note)

        present = {p.name for p in files}
        for name in sorted(set(indexed) - present):
            self.store.delete(where={"file": name})
            report.add(name, "removed", note="file no longer in the library folder")

        write_catalog_template(library_dir, [p for p in files if p.suffix.lower() in SUPPORTED], catalog)
        self._bm25_cache.clear()
        return report

    def refresh_metadata(self, library_dir: Path = LIBRARY_DIR) -> int:
        """Re-apply catalog.csv (titles, country, year...) without re-embedding anything."""
        catalog = read_catalog(library_dir)
        got = self.store.get(include=["metadatas"])
        ids, metadatas = [], []
        for chunk_id, meta in zip(got["ids"], got["metadatas"]):
            entry = catalog.get(meta["file"])
            if entry is None:
                continue
            fresh = _metadata(Path(meta["file"]), entry, meta["file_sha256"])
            # Chroma merges metadata on update, so a country removed from the catalog
            # must be deleted explicitly: setting a key to None removes it.
            stale = {k: None for k in meta if k.startswith(COUNTRY_FLAG) and k not in fresh}
            ids.append(chunk_id)
            metadatas.append({**stale, **fresh})
        if ids:
            self.store._collection.update(ids=ids, metadatas=metadatas)
        self._bm25_cache.clear()
        return len(ids)

    # ---- search

    def count(self) -> int:
        return len(self.store.get(include=[])["ids"])

    def _bm25(self, where: dict | None):
        from rank_bm25 import BM25Okapi

        key = json.dumps(where, sort_keys=True)
        if key not in self._bm25_cache:
            got = self.store.get(where=where, include=["documents", "metadatas"])
            corpus = [tokenize(text) for text in got["documents"]]
            index = BM25Okapi(corpus) if corpus else None
            vocab = [set(tokens) for tokens in corpus]
            self._bm25_cache[key] = (index, vocab, got["ids"], got["documents"], got["metadatas"])
        return self._bm25_cache[key]

    def search(self, query: str, k: int = 6, *, candidates: int = 30, **filters) -> list[Hit]:
        """Top-k chunks for the query, best first, within the filters."""
        where = build_where(**filters)
        index, vocab, ids, texts, metas = self._bm25(where)
        if not ids:
            return []

        hits: dict[str, Hit] = {}
        vector = self.store.similarity_search_with_score(
            query, k=min(candidates, len(ids)), filter=where)
        for rank, (doc, distance) in enumerate(vector, start=1):
            hit = hits.setdefault(doc.id, Hit(0, doc.id, doc.page_content, doc.metadata))
            hit.vector_score = round(1 - float(distance), 4)  # cosine similarity
            hit.fused_score += 1 / (RRF_K + rank)

        # A keyword hit is any chunk sharing a word with the query, ranked by BM25.
        # (BM25 scores can be zero or negative in small libraries, so the score
        # alone cannot decide whether a chunk matched.)
        terms = tokenize(query)
        scores = index.get_scores(terms)
        matched = [i for i in range(len(ids)) if vocab[i] & set(terms)]
        order = sorted(matched, key=lambda i: scores[i], reverse=True)[:candidates]
        for rank, i in enumerate(order, start=1):
            hit = hits.setdefault(ids[i], Hit(0, ids[i], texts[i], metas[i]))
            hit.keyword_score = round(float(scores[i]), 3)
            hit.fused_score += 1 / (RRF_K + rank)

        best = sorted(hits.values(), key=lambda h: h.fused_score, reverse=True)[:k]
        for rank, hit in enumerate(best, start=1):
            hit.rank = rank
            hit.fused_score = round(hit.fused_score, 5)
        return best
