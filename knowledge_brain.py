"""
knowledge_brain.py — Biblioteca de livros (RAG 100% local) + memória de trades com pesos adaptativos.

Biblioteca:
  * lê PDF (pypdf), EPUB (zip + HTML) e TXT/MD da pasta ./livros_financas;
  * divide em trechos e guarda no SQLite (brain_data/library.db);
  * busca SEMÂNTICA com ChromaDB persistente + embeddings locais (sentence-transformers, ou Ollama
    "nomic-embed-text" se preferir) e busca LEXICAL BM25 pura em Python (sempre disponível);
  * as duas são combinadas por Reciprocal Rank Fusion. Sem ChromaDB/modelo, roda só com BM25.
  * respostas: Ollama (llama3.1 / qwen2.5) se estiver rodando; senão, resposta extrativa com os trechos.

Memória (trades_memory.db):
  * cada operação (paper, real ou importada do backtest) com o contexto técnico exato e o resultado;
  * peso adaptativo por setup e por regime de mercado (bayesiano com decaimento exponencial).
"""
from __future__ import annotations

import html
import json
import logging
import math
import re
import sqlite3
import threading
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Optional

log = logging.getLogger("knowledge_brain")

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None

ALLOWED_EXT = {".pdf", ".epub", ".txt", ".md"}
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 180

STOPWORDS = set("""
a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos pelas para pra com sem
sob sobre entre até ate e ou mas que se é e eh ser são sao foi era como mais menos muito muita muitos
muitas já ja não nao sim isso isto esse essa este esta aquele aquela ao aos à às seu sua seus suas
ele ela eles elas eu tu você voce vocês nós nos lhe lhes me te quando onde qual quais porque pois também
tambem só so há ha ter tem têm tinha pode podem deve devem the of and to in is it that for on with as
are be this by an or at from was were which not but have has had will can if their its they you
""".split())


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", normalize(text)) if len(t) > 1 and t not in STOPWORDS]


# ----------------------------------------------------------------------------------------------
# Extração de texto
# ----------------------------------------------------------------------------------------------
def extract_pdf(path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        if txt.strip():
            pages.append((i, txt))
    return pages


def _strip_html(raw: str) -> str:
    raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</h\d>|</li>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return html.unescape(raw)


def extract_epub(path: Path) -> list[tuple[int, str]]:
    """EPUB = zip de XHTML. Lê na ordem do 'spine' do OPF; cada capítulo vira uma 'página'."""
    out = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        order: list[str] = []
        try:
            container = z.read("META-INF/container.xml").decode("utf-8", "ignore")
            opf_path = re.search(r'full-path="([^"]+)"', container).group(1)
            opf = z.read(opf_path).decode("utf-8", "ignore")
            base = opf_path.rsplit("/", 1)[0] + "/" if "/" in opf_path else ""
            manifest = dict(re.findall(r'<item[^>]*?id="([^"]+)"[^>]*?href="([^"]+)"', opf))
            manifest.update({i: h for h, i in re.findall(r'<item[^>]*?href="([^"]+)"[^>]*?id="([^"]+)"', opf)})
            for idref in re.findall(r'<itemref[^>]*?idref="([^"]+)"', opf):
                if idref in manifest:
                    order.append(base + manifest[idref])
        except Exception:
            order = []
        if not order:
            order = sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
        for i, name in enumerate(order, start=1):
            try:
                txt = _strip_html(z.read(name).decode("utf-8", "ignore"))
            except KeyError:
                continue
            if txt.strip():
                out.append((i, txt))
    return out


def extract_txt(path: Path) -> list[tuple[int, str]]:
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    # "páginas" virtuais de ~3000 caracteres para citação
    return [(i // 3000 + 1, text[i:i + 3000]) for i in range(0, len(text), 3000)]


def extract_any(path: Path) -> list[tuple[int, str]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return extract_pdf(path)
    if ext == ".epub":
        return extract_epub(path)
    return extract_txt(path)


def chunk_pages(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    chunks = []
    for page, text in pages:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        start = 0
        while start < len(text):
            end = min(len(text), start + CHUNK_SIZE)
            if end < len(text):  # tenta cortar no fim de frase
                cut = max(text.rfind(". ", start + CHUNK_SIZE // 2, end), text.rfind("\n", start + CHUNK_SIZE // 2, end))
                if cut > start:
                    end = cut + 1
            piece = text[start:end].strip()
            if len(piece) > 60:
                chunks.append((page, piece))
            if end >= len(text):
                break
            start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


# ----------------------------------------------------------------------------------------------
# Ollama (LLM local opcional)
# ----------------------------------------------------------------------------------------------
class OllamaClient:
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3.1",
                 embed_model: str = "nomic-embed-text") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self._cache: tuple[float, list[str]] = (0.0, [])
        self.online = False

    def models(self, force: bool = False) -> list[str]:
        if httpx is None:
            return []
        if not force and time.time() - self._cache[0] < (15 if self.online else 30):
            return self._cache[1]
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=1.0)
            r.raise_for_status()
            names = [m["name"] for m in r.json().get("models", [])]
            self.online = True
        except Exception:
            names = []
            self.online = False
        self._cache = (time.time(), names)
        return names

    def _has(self, model: str) -> bool:
        names = self.models()
        return any(n == model or n.split(":")[0] == model.split(":")[0] for n in names)

    def chat_available(self) -> bool:
        return self._has(self.model)

    def embed_available(self) -> bool:
        return self._has(self.embed_model)

    def chat(self, messages: list[dict], timeout: float = 120.0, temperature: float = 0.2) -> str:
        r = httpx.post(f"{self.base_url}/api/chat", timeout=timeout, json={
            "model": self.model, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192},
        })
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            r = httpx.post(f"{self.base_url}/api/embed", timeout=120,
                           json={"model": self.embed_model, "input": texts})
            r.raise_for_status()
            return r.json()["embeddings"]
        except Exception:
            out = []
            for t in texts:
                r = httpx.post(f"{self.base_url}/api/embeddings", timeout=60,
                               json={"model": self.embed_model, "prompt": t})
                r.raise_for_status()
                out.append(r.json()["embedding"])
            return out


# ----------------------------------------------------------------------------------------------
# BM25 (busca lexical, sempre disponível)
# ----------------------------------------------------------------------------------------------
class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.ids: list[int] = []
        self.tfs: list[Counter] = []
        self.lens: list[int] = []
        self.df: Counter = Counter()
        self.avgdl = 0.0

    def build(self, rows: list[tuple[int, str]]) -> None:
        self.ids, self.tfs, self.lens, self.df = [], [], [], Counter()
        for cid, text in rows:
            toks = tokenize(text)
            tf = Counter(toks)
            self.ids.append(cid)
            self.tfs.append(tf)
            self.lens.append(len(toks))
            self.df.update(tf.keys())
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0

    def search(self, query: str, k: int = 8) -> list[tuple[int, float]]:
        q = tokenize(query)
        if not q or not self.ids:
            return []
        n = len(self.ids)
        scores = []
        for idx, tf in enumerate(self.tfs):
            s = 0.0
            dl = self.lens[idx] or 1
            for term in q:
                f = tf.get(term)
                if not f:
                    continue
                idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            if s > 0:
                scores.append((self.ids[idx], s))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]


# ----------------------------------------------------------------------------------------------
# Biblioteca
# ----------------------------------------------------------------------------------------------
class BookLibrary:
    def __init__(self, base_dir: Path, ollama: OllamaClient,
                 st_model: str = "paraphrase-multilingual-MiniLM-L12-v2") -> None:
        self.books_dir = base_dir / "livros_financas"
        self.data_dir = base_dir / "brain_data"
        self.books_dir.mkdir(exist_ok=True)
        self.data_dir.mkdir(exist_ok=True)
        self.ollama = ollama
        self.st_model_name = st_model
        self.db_path = self.data_dir / "library.db"
        self._db_lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS books(
                id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT UNIQUE, title TEXT, size INTEGER,
                pages INTEGER DEFAULT 0, chunks INTEGER DEFAULT 0, status TEXT, error TEXT,
                embedded_with TEXT, added_at REAL);
            CREATE TABLE IF NOT EXISTS chunks(
                id INTEGER PRIMARY KEY AUTOINCREMENT, book_id INTEGER, idx INTEGER, page INTEGER, text TEXT);
            CREATE INDEX IF NOT EXISTS ix_chunks_book ON chunks(book_id);
        """)
        self._conn.commit()
        self._bm25: Optional[BM25Index] = None
        self._bm25_dirty = True
        self._st = None
        self._chroma_client = None
        self._collection = None
        self.embed_backend = "nenhum"
        self.semantic_error = ""
        self._index_lock = threading.Lock()
        self.on_change: Optional[Callable[[], None]] = None
        self._ready_event = threading.Event()

    # ------------------------------------------------------------------ backends
    def init_backends(self) -> None:
        """Carrega ChromaDB + modelo de embeddings (lento: roda em thread no início)."""
        try:
            import chromadb
            self._chroma_client = chromadb.PersistentClient(path=str(self.data_dir / "chroma"))
        except Exception as exc:
            self.semantic_error = f"ChromaDB indisponível: {exc}"
            log.warning(self.semantic_error)
        if self._chroma_client is not None:
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.st_model_name)
                self.embed_backend = f"st:{self.st_model_name}"
            except Exception as exc:
                self.semantic_error = f"sentence-transformers indisponível ({exc})"
                log.warning(self.semantic_error)
                if self.ollama.embed_available():
                    self.embed_backend = f"ollama:{self.ollama.embed_model}"
                    self.semantic_error = ""
            if self.embed_backend != "nenhum":
                slug = re.sub(r"[^a-zA-Z0-9]+", "_", self.embed_backend)[:40].strip("_")
                self._collection = self._chroma_client.get_or_create_collection(
                    name=f"livros_{slug}", embedding_function=None, metadata={"hnsw:space": "cosine"})
        self._ready_event.set()
        self._notify()

    def semantic_ready(self) -> bool:
        return self._collection is not None

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if self.embed_backend.startswith("st:") and self._st is not None:
            return self._st.encode(texts, batch_size=32, show_progress_bar=False,
                                   normalize_embeddings=True).tolist()
        if self.embed_backend.startswith("ollama:"):
            return self.ollama.embed(texts)
        raise RuntimeError("sem modelo de embeddings")

    def _notify(self) -> None:
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                log.exception("on_change")

    # ------------------------------------------------------------------ banco
    def _q(self, sql: str, args: tuple = (), many: bool = False):
        with self._db_lock:
            cur = self._conn.executemany(sql, args) if many else self._conn.execute(sql, args)
            self._conn.commit()
            return cur

    def list_books(self) -> list[dict]:
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT id, filename, title, size, pages, chunks, status, error, embedded_with, added_at "
                "FROM books ORDER BY added_at DESC").fetchall()
        keys = ["id", "filename", "title", "size", "pages", "chunks", "status", "error", "embedded_with", "added_at"]
        return [dict(zip(keys, r)) for r in rows]

    def status(self) -> dict:
        books = self.list_books()
        return {
            "books": len(books),
            "chunks": sum(b["chunks"] or 0 for b in books),
            "semantic": self.semantic_ready(),
            "embed_backend": self.embed_backend,
            "semantic_error": self.semantic_error,
            "loading": not self._ready_event.is_set(),
            "folder": str(self.books_dir),
        }

    # ------------------------------------------------------------------ indexação
    def register_file(self, path: Path) -> int:
        title = re.sub(r"[_\-]+", " ", path.stem).strip()
        with self._db_lock:
            row = self._conn.execute("SELECT id FROM books WHERE filename=?", (path.name,)).fetchone()
            if row:
                self._conn.execute("UPDATE books SET status='na fila', error=NULL, size=? WHERE id=?",
                                   (path.stat().st_size, row[0]))
                self._conn.commit()
                return row[0]
            cur = self._conn.execute(
                "INSERT INTO books(filename, title, size, status, added_at) VALUES(?,?,?,?,?)",
                (path.name, title, path.stat().st_size, "na fila", time.time()))
            self._conn.commit()
            return cur.lastrowid

    def index_file(self, path: Path) -> dict:
        book_id = self.register_file(path)
        self._notify()
        with self._index_lock:
            try:
                self._q("UPDATE books SET status='lendo' WHERE id=?", (book_id,))
                self._notify()
                pages = extract_any(path)
                if not pages:
                    raise RuntimeError("nenhum texto extraído (PDF escaneado? use um PDF com texto/OCR)")
                chunks = chunk_pages(pages)
                self._remove_chunks(book_id)
                self._q("INSERT INTO chunks(book_id, idx, page, text) VALUES(?,?,?,?)",
                        [(book_id, i, p, t) for i, (p, t) in enumerate(chunks)], many=True)
                self._q("UPDATE books SET pages=?, chunks=?, status='indexando' WHERE id=?",
                        (len(pages), len(chunks), book_id))
                self._bm25_dirty = True
                self._notify()
                embedded = self._embed_book(book_id)
                self._q("UPDATE books SET status='indexado', embedded_with=? WHERE id=?",
                        (embedded, book_id))
                log.info("Livro indexado: %s (%d trechos)", path.name, len(chunks))
                return {"ok": True, "book_id": book_id, "chunks": len(chunks)}
            except Exception as exc:
                log.exception("falha ao indexar %s", path)
                self._q("UPDATE books SET status='erro', error=? WHERE id=?", (str(exc)[:500], book_id))
                return {"ok": False, "book_id": book_id, "error": str(exc)}
            finally:
                self._notify()

    def _embed_book(self, book_id: int) -> Optional[str]:
        self._ready_event.wait(timeout=600)
        if not self.semantic_ready():
            return None
        with self._db_lock:
            rows = self._conn.execute("SELECT c.id, c.text, c.page, b.title FROM chunks c JOIN books b "
                                      "ON b.id=c.book_id WHERE c.book_id=? ORDER BY c.idx", (book_id,)).fetchall()
        try:
            self._collection.delete(where={"book_id": book_id})
        except Exception:
            pass
        for i in range(0, len(rows), 64):
            batch = rows[i:i + 64]
            embs = self._embed([r[1] for r in batch])
            self._collection.add(
                ids=[str(r[0]) for r in batch], embeddings=embs, documents=[r[1] for r in batch],
                metadatas=[{"book_id": book_id, "page": int(r[2]), "title": r[3]} for r in batch])
        return self.embed_backend

    def _remove_chunks(self, book_id: int) -> None:
        self._q("DELETE FROM chunks WHERE book_id=?", (book_id,))
        if self._collection is not None:
            try:
                self._collection.delete(where={"book_id": book_id})
            except Exception:
                pass
        self._bm25_dirty = True

    def delete_book(self, book_id: int, delete_file: bool = True) -> bool:
        with self._db_lock:
            row = self._conn.execute("SELECT filename FROM books WHERE id=?", (book_id,)).fetchone()
        if not row:
            return False
        self._remove_chunks(book_id)
        self._q("DELETE FROM books WHERE id=?", (book_id,))
        if delete_file:
            p = self.books_dir / row[0]
            if p.exists():
                p.unlink()
        self._notify()
        return True

    def scan_folder(self) -> list[Path]:
        """Arquivos colocados direto na pasta ./livros_financas que ainda não foram indexados."""
        known = {b["filename"]: b for b in self.list_books()}
        pending = []
        for p in sorted(self.books_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_EXT:
                b = known.get(p.name)
                if b is None or b["status"] in ("na fila", "lendo", "indexando") or \
                        (b["status"] == "indexado" and self.semantic_ready() and b["embedded_with"] != self.embed_backend):
                    pending.append(p)
        return pending

    def reindex_all(self) -> int:
        n = 0
        for b in self.list_books():
            p = self.books_dir / b["filename"]
            if p.exists():
                self.index_file(p)
                n += 1
        return n

    # ------------------------------------------------------------------ busca
    def _get_bm25(self) -> BM25Index:
        if self._bm25 is None or self._bm25_dirty:
            with self._db_lock:
                rows = self._conn.execute("SELECT id, text FROM chunks").fetchall()
            idx = BM25Index()
            idx.build(rows)
            self._bm25 = idx
            self._bm25_dirty = False
        return self._bm25

    def _fetch_chunks(self, ids: list[int]) -> dict[int, dict]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._db_lock:
            rows = self._conn.execute(
                f"SELECT c.id, c.text, c.page, b.title, b.id FROM chunks c JOIN books b ON b.id=c.book_id "
                f"WHERE c.id IN ({marks})", tuple(ids)).fetchall()
        return {r[0]: {"chunk_id": r[0], "text": r[1], "page": r[2], "title": r[3], "book_id": r[4]} for r in rows}

    def search(self, query: str, k: int = 5) -> list[dict]:
        lexical = self._get_bm25().search(query, k=k * 3)
        semantic: list[tuple[int, float]] = []
        if self.semantic_ready():
            try:
                emb = self._embed([query])[0]
                res = self._collection.query(query_embeddings=[emb], n_results=k * 3)
                ids = res.get("ids", [[]])[0]
                dists = res.get("distances", [[]])[0]
                semantic = [(int(i), 1 - float(dd)) for i, dd in zip(ids, dists)]
            except Exception as exc:
                log.warning("busca semântica falhou: %s", exc)
        # Reciprocal Rank Fusion
        fused: dict[int, float] = defaultdict(float)
        for rank, (cid, _) in enumerate(lexical):
            fused[cid] += 1.0 / (60 + rank)
        for rank, (cid, _) in enumerate(semantic):
            fused[cid] += 1.2 / (60 + rank)
        top = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        info = self._fetch_chunks([cid for cid, _ in top])
        sem_map, lex_map = dict(semantic), dict(lexical)
        out = []
        for cid, score in top:
            if cid in info:
                item = info[cid]
                item["score"] = round(score * 1000, 2)
                item["via"] = "+".join(x for x, m in (("semântica", sem_map), ("bm25", lex_map)) if cid in m)
                out.append(item)
        return out


# ----------------------------------------------------------------------------------------------
# Memória de trades + pesos adaptativos
# ----------------------------------------------------------------------------------------------
class TradeMemory:
    MODE_WEIGHT = {"paper": 1.0, "real": 1.2, "backtest": 0.35}

    def __init__(self, db_path: Path) -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS trades(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                opened_at REAL, closed_at REAL, symbol TEXT, source TEXT, mode TEXT, origin TEXT,
                setup TEXT, direction TEXT, entry REAL, stop_loss REAL, take_profit REAL,
                exit REAL, qty REAL, pnl REAL, pnl_r REAL, fees REAL, result TEXT, exit_reason TEXT,
                score REAL, patterns TEXT, context TEXT, hour INTEGER, regime TEXT, atr_pct REAL);
            CREATE INDEX IF NOT EXISTS ix_trades_setup ON trades(setup, closed_at);
        """)
        self._conn.commit()
        self._wcache: dict[tuple, tuple[float, float]] = {}

    def _exec(self, sql: str, args: tuple = (), many: bool = False):
        with self._lock:
            cur = self._conn.executemany(sql, args) if many else self._conn.execute(sql, args)
            self._conn.commit()
            return cur

    def _rows(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            cur = self._conn.execute(sql, args)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def open_trade(self, *, symbol: str, source: str, mode: str, origin: str, setup: Optional[str],
                   direction: str, entry: float, stop_loss: float, take_profit: Optional[float], qty: float,
                   score: Optional[float] = None, patterns: Optional[list] = None,
                   context: Optional[dict] = None) -> int:
        ctx = context or {}
        cur = self._exec(
            "INSERT INTO trades(opened_at, symbol, source, mode, origin, setup, direction, entry, stop_loss, "
            "take_profit, qty, score, patterns, context, hour, regime, atr_pct) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), symbol, source, mode, origin, setup or "MANUAL", direction, entry, stop_loss,
             take_profit, qty, score, json.dumps(patterns or []), json.dumps(ctx),
             int(ctx.get("hour", time.localtime().tm_hour)), ctx.get("regime"), ctx.get("atr_pct")))
        return cur.lastrowid

    def close_trade(self, trade_id: int, *, exit_price: float, pnl: float, pnl_r: float, fees: float,
                    exit_reason: str) -> None:
        self._exec("UPDATE trades SET closed_at=?, exit=?, pnl=?, pnl_r=?, fees=?, result=?, exit_reason=? "
                   "WHERE id=?", (time.time(), exit_price, pnl, pnl_r, fees,
                                  "gain" if pnl > 0 else "loss", exit_reason, trade_id))
        self._wcache.clear()

    def import_backtest(self, trades: list[dict], symbol: str, source: str) -> int:
        rows = []
        for t in trades:
            ctx = t.get("context") or {}
            rows.append((t["entry_time"], t["exit_time"], symbol, source, "backtest", "backtest", t["setup"],
                         t["direction"], t["entry"], t["stop_loss"], t["take_profit"], t["exit"], t["qty"],
                         t["pnl"], t["pnl_r"], 0.0, t["result"], t["exit_reason"], t.get("score"),
                         json.dumps(t.get("patterns") or []), json.dumps(ctx), int(ctx.get("hour", 0)),
                         ctx.get("regime"), ctx.get("atr_pct")))
        self._exec("INSERT INTO trades(opened_at, closed_at, symbol, source, mode, origin, setup, direction, "
                   "entry, stop_loss, take_profit, exit, qty, pnl, pnl_r, fees, result, exit_reason, score, "
                   "patterns, context, hour, regime, atr_pct) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   rows, many=True)
        self._wcache.clear()
        return len(rows)

    def clear_backtest(self) -> int:
        cur = self._exec("DELETE FROM trades WHERE mode='backtest'")
        self._wcache.clear()
        return cur.rowcount

    def list_trades(self, limit: int = 100, include_backtest: bool = False) -> list[dict]:
        where = "" if include_backtest else "WHERE mode != 'backtest'"
        rows = self._rows(f"SELECT * FROM trades {where} ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["patterns"] = json.loads(r["patterns"] or "[]")
            r["context"] = json.loads(r["context"] or "{}")
        return rows

    # -------------------------------------------------------------- pesos
    @staticmethod
    def _weight_from(rows: list[dict]) -> tuple[float, dict]:
        a, b = 2.0, 2.0  # prior Beta(2,2): começa neutro
        r_sum = w_sum = 0.0
        for k, r in enumerate(rows):
            w = (0.93 ** k) * TradeMemory.MODE_WEIGHT.get(r["mode"], 1.0)
            if r["result"] == "gain":
                a += w
            else:
                b += w
            r_sum += w * max(-2.0, min(4.0, r["pnl_r"] or 0.0))
            w_sum += w
        p = a / (a + b)
        exp_r = r_sum / w_sum if w_sum else 0.0
        confidence = w_sum / (w_sum + 4.0)  # poucos trades = pouca influência da expectativa
        weight = 1.0 + 1.2 * (p - 0.5) + 0.25 * confidence * max(-1.0, min(1.0, exp_r))
        return max(0.4, min(1.6, weight)), {"p_win": round(p, 3), "exp_r": round(exp_r, 3)}

    def setup_weight(self, setup: str, regime: Optional[str] = None) -> float:
        key = (setup, regime)
        hit = self._wcache.get(key)
        if hit and time.time() - hit[0] < 30:
            return hit[1]
        rows = self._rows("SELECT result, pnl_r, mode, regime FROM trades WHERE setup=? AND closed_at IS NOT NULL "
                          "ORDER BY closed_at DESC LIMIT 60", (setup,))
        w, _ = self._weight_from(rows)
        if regime:
            reg_rows = [r for r in rows if r["regime"] == regime]
            if len(reg_rows) >= 5:
                wr, _ = self._weight_from(reg_rows)
                w = 0.6 * wr + 0.4 * w
        self._wcache[key] = (time.time(), w)
        return w

    def insights(self) -> dict:
        from analysis_engine import PATTERNS, SETUP_INFO, SETUPS
        all_rows = self._rows("SELECT * FROM trades WHERE closed_at IS NOT NULL ORDER BY closed_at DESC LIMIT 2000")
        live = [r for r in all_rows if r["mode"] != "backtest"]
        setups = []
        learnings: list[str] = []
        for s in SETUPS:
            rows = [r for r in all_rows if r["setup"] == s][:60]
            w, extra = self._weight_from(rows)
            n = len(rows)
            wins = sum(1 for r in rows if r["result"] == "gain")
            gp = sum(r["pnl"] for r in rows if (r["pnl"] or 0) > 0)
            gl = -sum(r["pnl"] for r in rows if (r["pnl"] or 0) <= 0)
            regimes = {}
            for reg in ("tendencia_alta", "tendencia_baixa", "lateral"):
                rr = [r for r in rows if r["regime"] == reg]
                if rr:
                    regimes[reg] = {"n": len(rr), "win_rate": round(sum(r["result"] == "gain" for r in rr) / len(rr) * 100, 1),
                                    "weight": round(self._weight_from(rr)[0], 3)}
            setups.append({
                "setup": s, "nome": SETUP_INFO[s]["nome"], "n": n,
                "win_rate": round(wins / n * 100, 1) if n else None,
                "profit_factor": round(gp / gl, 2) if gl > 0 else None,
                "avg_r": round(sum((r["pnl_r"] or 0) for r in rows) / n, 3) if n else None,
                "weight": round(w, 3), "p_win": extra["p_win"], "exp_r": extra["exp_r"],
                "last": "".join("G" if r["result"] == "gain" else "L" for r in rows[:12]),
                "regimes": regimes,
            })
            if n >= 5:
                status = "reforçado" if w > 1.08 else ("penalizado" if w < 0.92 else "neutro")
                learnings.append(f"{SETUP_INFO[s]['nome']}: {wins}/{n} acertos ({wins / n * 100:.0f}%) → peso "
                                 f"{w:.2f} ({status}).")
                for reg, info in regimes.items():
                    if info["n"] >= 5 and info["win_rate"] < 35:
                        learnings.append(f"{SETUP_INFO[s]['nome']} está falhando em {reg.replace('_', ' ')} "
                                         f"({info['win_rate']:.0f}% em {info['n']} trades) → pontuação reduzida nesse regime.")
                    elif info["n"] >= 5 and info["win_rate"] > 60:
                        learnings.append(f"{SETUP_INFO[s]['nome']} funciona bem em {reg.replace('_', ' ')} "
                                         f"({info['win_rate']:.0f}% em {info['n']} trades).")
        by_hour = defaultdict(lambda: [0, 0])
        for r in all_rows:
            by_hour[r["hour"]][0] += 1
            by_hour[r["hour"]][1] += r["result"] == "gain"
        hours = [{"hour": h, "n": v[0], "win_rate": round(v[1] / v[0] * 100, 1)} for h, v in sorted(by_hour.items())]
        good_hours = [h for h in hours if h["n"] >= 5]
        if good_hours:
            best = max(good_hours, key=lambda x: x["win_rate"])
            worst = min(good_hours, key=lambda x: x["win_rate"])
            if best["hour"] != worst["hour"]:
                learnings.append(f"Melhor horário: {best['hour']:02d}h ({best['win_rate']:.0f}% de acerto); "
                                 f"pior: {worst['hour']:02d}h ({worst['win_rate']:.0f}%).")
        by_pat = defaultdict(lambda: [0, 0])
        for r in all_rows:
            for p in json.loads(r["patterns"] or "[]"):
                by_pat[p][0] += 1
                by_pat[p][1] += r["result"] == "gain"
        patterns = sorted(
            [{"pattern": p, "nome": PATTERNS.get(p, {}).get("nome", p), "n": v[0],
              "win_rate": round(v[1] / v[0] * 100, 1)} for p, v in by_pat.items()],
            key=lambda x: x["n"], reverse=True)
        for p in patterns:
            if p["n"] >= 6 and p["win_rate"] >= 62:
                learnings.append(f"Quando aparece {p['nome']} junto do setup, o acerto sobe para {p['win_rate']:.0f}%.")
        if not learnings:
            learnings.append("Ainda há poucos trades fechados. Opere no paper trading ou importe um backtest "
                             "para o cérebro começar a ajustar os pesos.")
        return {
            "setups": setups, "hours": hours, "patterns": patterns[:12], "learnings": learnings,
            "totals": {
                "trades": len(all_rows), "live_trades": len(live),
                "backtest_trades": len(all_rows) - len(live),
                "win_rate_live": round(sum(r["result"] == "gain" for r in live) / len(live) * 100, 1) if live else None,
                "pnl_live": round(sum(r["pnl"] or 0 for r in live), 2),
            },
        }


# ----------------------------------------------------------------------------------------------
# Fachada: Cérebro
# ----------------------------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "Você é o consultor técnico do BugQuant. Responda em português do Brasil, de forma direta, usando "
    "SOMENTE os trechos dos livros fornecidos como base. Cite a fonte no formato [Título, p.X]. Se os "
    "trechos não cobrirem a pergunta, diga isso claramente. Não dê recomendação de investimento "
    "personalizada; explique o fundamento técnico."
)


class KnowledgeBrain:
    def __init__(self, base_dir: Path, ollama_url: str = "http://localhost:11434", chat_model: str = "llama3.1",
                 embed_model: str = "nomic-embed-text") -> None:
        self.ollama = OllamaClient(ollama_url, chat_model, embed_model)
        self.library = BookLibrary(base_dir, self.ollama)
        self.memory = TradeMemory(base_dir / "trades_memory.db")
        self._parecer_cache: dict[tuple, tuple[float, dict]] = {}

    def configure_ollama(self, url: Optional[str] = None, chat_model: Optional[str] = None,
                         embed_model: Optional[str] = None) -> None:
        if url:
            self.ollama.base_url = url.rstrip("/")
        if chat_model:
            self.ollama.model = chat_model
        if embed_model:
            self.ollama.embed_model = embed_model
        self.ollama.models(force=True)

    def status(self) -> dict:
        models = self.ollama.models()
        return {
            "library": self.library.status(),
            "ollama": {"online": self.ollama.online, "models": models,
                       "chat_model": self.ollama.model, "chat_ready": self.ollama.chat_available(),
                       "embed_model": self.ollama.embed_model, "url": self.ollama.base_url},
        }

    @staticmethod
    def _context_block(passages: list[dict]) -> str:
        return "\n\n".join(f"[{p['title']}, p.{p['page']}]\n{p['text']}" for p in passages)

    @staticmethod
    def _extractive(question: str, passages: list[dict], max_sentences: int = 5) -> str:
        q = set(tokenize(question))
        scored = []
        for p in passages:
            for sent in re.split(r"(?<=[.!?])\s+", p["text"].replace("\n", " ")):
                toks = set(tokenize(sent))
                if len(sent) < 40 or not toks:
                    continue
                overlap = len(q & toks)
                if overlap:
                    scored.append((overlap / math.sqrt(len(toks)), sent.strip(), p))
        scored.sort(key=lambda x: x[0], reverse=True)
        seen, lines = set(), []
        for _, sent, p in scored:
            key = sent[:60]
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"• {sent} [{p['title']}, p.{p['page']}]")
            if len(lines) >= max_sentences:
                break
        if not lines:
            lines = [f"• {p['text'][:280].strip()}… [{p['title']}, p.{p['page']}]" for p in passages[:3]]
        return "\n".join(lines)

    def ask(self, question: str, k: int = 5) -> dict:
        passages = self.library.search(question, k=k)
        if not passages:
            return {"answer": "Não encontrei nada nos seus livros sobre isso. Envie livros na aba Biblioteca "
                              "(PDF com texto, EPUB ou TXT) e tente de novo.", "sources": [], "engine": "nenhum"}
        if self.ollama.chat_available():
            try:
                answer = self.ollama.chat([
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Trechos dos livros:\n\n{self._context_block(passages)}\n\n"
                                                f"Pergunta: {question}"},
                ])
                return {"answer": answer, "sources": passages, "engine": f"ollama:{self.ollama.model}"}
            except Exception as exc:
                log.warning("Ollama falhou, usando modo extrativo: %s", exc)
        return {"answer": "Modo offline (sem LLM) — trechos mais relevantes dos seus livros:\n\n" +
                          self._extractive(question, passages), "sources": passages, "engine": "extrativo"}

    def signal_query(self, signal: dict) -> str:
        from analysis_engine import SETUP_INFO
        ctx = signal.get("context", {})
        parts = [SETUP_INFO.get(signal["setup"], {}).get("busca", signal["setup"])]
        parts += signal.get("pattern_names", [])
        rsi = ctx.get("rsi")
        if rsi is not None:
            parts.append("RSI sobrevendido" if rsi < 35 else ("RSI sobrecomprado" if rsi > 65 else "RSI"))
        if abs(ctx.get("vwap_dist_atr") or 9) < 0.7:
            parts.append("perto da VWAP")
        if (ctx.get("vol_ratio") or 0) > 1.5:
            parts.append("volume alto")
        parts.append("tendência de alta" if ctx.get("regime") == "tendencia_alta" else
                     ("tendência de baixa" if ctx.get("regime") == "tendencia_baixa" else "mercado lateral"))
        parts.append("compra" if signal["direction"] == "buy" else "venda")
        return " ".join(parts)

    def parecer_for_signal(self, signal: dict, use_llm: bool = True) -> dict:
        key = (signal["setup"], signal["direction"], tuple(sorted(signal.get("patterns", []))),
               signal.get("context", {}).get("regime"))
        hit = self._parecer_cache.get(key)
        if hit and time.time() - hit[0] < 600:
            return {**hit[1], "signal_id": signal["id"], "cached": True}
        query = self.signal_query(signal)
        passages = self.library.search(query, k=3)
        weight = self.memory.setup_weight(signal["setup"], signal.get("context", {}).get("regime"))
        head = (f"{signal['label']} · {signal['nome']} · score {signal['score']:.0f} "
                f"(peso aprendido {weight:.2f})")
        if not passages:
            result = {"title": head, "text": "Biblioteca vazia ou sem trechos relacionados. Envie livros na aba "
                                             "Biblioteca & Cérebro para receber o fundamento técnico aqui.",
                      "sources": [], "engine": "nenhum", "query": query}
        elif use_llm and self.ollama.chat_available():
            try:
                text = self.ollama.chat([
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content":
                        f"Leitura atual do gráfico: {signal['label']} pelo setup {signal['nome']}. "
                        f"Motivo: {signal['reason']} Confluências: {', '.join(signal.get('confluences', []))}.\n\n"
                        f"Trechos dos livros:\n\n{self._context_block(passages)}\n\n"
                        "Em até 4 frases: explique o fundamento técnico dessa leitura segundo os livros e "
                        "cite um cuidado de gestão de risco mencionado neles."},
                ], timeout=60)
                result = {"title": head, "text": text, "sources": passages, "engine": f"ollama:{self.ollama.model}",
                          "query": query}
            except Exception as exc:
                log.warning("parecer via Ollama falhou: %s", exc)
                result = {"title": head, "text": self._extractive(query, passages, 3), "sources": passages,
                          "engine": "extrativo", "query": query}
        else:
            result = {"title": head, "text": self._extractive(query, passages, 3), "sources": passages,
                      "engine": "extrativo", "query": query}
        for s in result["sources"]:
            s["text"] = s["text"][:600]
        self._parecer_cache[key] = (time.time(), result)
        return {**result, "signal_id": signal["id"], "cached": False}
