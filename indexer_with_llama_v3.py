# indexer_with_llama_v3.py
# ------------------------------------------------------------
# Local document index & Q/A with LlamaIndex
# - Persistent index on disk (fast reload)
# - FAST MODE (--fast) and LOAD-ONLY (--load-only)
# - Cleaner answers: --answer-only (hide context)
# - Tighter retrieval: compact synthesis + similarity cutoff
# - Tools: --list, --stats, --grep, --summarize-file, subset filters
# - Health: --find-duplicates, --find-name-dupes, --check-files, --error-report
# - Control: --dry-run, --rebuild, --exclude-dirs, --exclude-ext
# - LLM switch: --llm mock|openai|ollama (+ model flags)
# - Fallback snippet answer when LLM returns empty
# - NTSB special: --ntsb-top-causes N (instant tally, no LLM)
# - Quiet parsing: PyMuPDF first; pdfminer warnings muted
# ------------------------------------------------------------

import os, json, hashlib, time, argparse, fnmatch, re, shutil, sys, string, collections, logging
from pathlib import Path
from typing import List, Tuple
from collections import defaultdict

# Silence pdfminer warnings
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# ========== USER PATHS ==========
DATA_DIR    = r"C:\Users\mideo\Documents\index_storage\extracted"          # where your PDFs live
PERSIST_DIR = r"C:\Users\mideo\Documents\index_storage\_indices\extracted" # where the index JSONs live
MANIFEST    = os.path.join(PERSIST_DIR, "ingested_manifest.json")
SUMMARY_DIR = os.path.join(PERSIST_DIR, "_summaries")
# ================================

# ---- Embedding model ----
USE_LOCAL_EMB    = True
LOCAL_EMB_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"
# -------------------------

# ====== LlamaIndex imports ======
from llama_index.core import (
    VectorStoreIndex, SimpleDirectoryReader, StorageContext,
    load_index_from_storage, Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor

if USE_LOCAL_EMB:
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    Settings.embed_model = HuggingFaceEmbedding(model_name=LOCAL_EMB_MODEL)

Settings.node_parser = SentenceSplitter(chunk_size=1024, chunk_overlap=100)
Settings.num_output = 1024
# ================================


# -------------------- Pretty helpers --------------------

def _h(title: str):
    print(f"\n{title}\n" + "-" * len(title))

def _pad(s: str, n: int) -> str:
    return (s[:n-1] + "…") if len(s) > n else s.ljust(n)

def _fmt_ms(sec: float) -> str:
    return f"{sec:.1f}s"


# -------------------- LLM selection --------------------

def configure_llm(llm_choice: str, openai_model: str, ollama_model: str):
    llm_choice = (llm_choice or "mock").lower()

    if llm_choice == "mock":
        from llama_index.core.llms.mock import MockLLM
        Settings.llm = MockLLM()
        print("LLM: MockLLM (no API key required)")
        return

    if llm_choice == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            print(
                "ERROR: OPENAI_API_KEY not set. In PowerShell run:\n"
                '$env:OPENAI_API_KEY="YOUR_KEY_HERE"\n', file=sys.stderr
            )
            sys.exit(1)
        from llama_index.llms.openai import OpenAI
        Settings.llm = OpenAI(model=openai_model or "gpt-4o-mini")
        print(f"LLM: OpenAI ({openai_model or 'gpt-4o-mini'})")
        return

    if llm_choice == "ollama":
        from llama_index.llms.ollama import Ollama
        Settings.llm = Ollama(model=ollama_model or "llama3:8b")
        print(f"LLM: Ollama ({ollama_model or 'llama3:8b'})")
        return

    print(f"Unknown --llm '{llm_choice}'. Use mock|openai|ollama.", file=sys.stderr)
    sys.exit(1)


# -------------------- FS helpers --------------------

def _doc_fingerprint(path: Path) -> str:
    s = path.stat()
    base = f"{path.as_posix()}|{s.st_size}|{int(s.st_mtime)}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()

def _scan_files(root: str, exclude_dirs: List[str] = None, exclude_ext: List[str] = None) -> List[Path]:
    exts = {".pdf", ".txt", ".md", ".docx", ".csv", ".json"}
    if exclude_ext:
        exts -= set(e.lower().strip() for e in exclude_ext)
    skip_dirs = set(d.strip().lower() for d in (exclude_dirs or []))
    out = []
    root_p = Path(root)
    if not root_p.exists():
        return out
    for p in root_p.rglob("*"):
        if p.is_dir():
            if p.name.lower() in skip_dirs:
                continue
        else:
            if p.suffix.lower() in exts:
                out.append(p)
    return out

def _load_manifest() -> dict:
    if not os.path.exists(MANIFEST):
        return {}
    try:
        with open(MANIFEST, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def _save_manifest(m: dict):
    os.makedirs(PERSIST_DIR, exist_ok=True)
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)

def _persist_exists() -> bool:
    needed = ["docstore.json", "index_store.json", "vector_store.json"]
    return os.path.isdir(PERSIST_DIR) and all(
        os.path.exists(os.path.join(PERSIST_DIR, f)) for f in needed
    )

def _changed_files(manifest_old: dict, current_files: List[Path]) -> Tuple[List[Path], List[str], dict]:
    new_or_changed, missing = [], []
    current_map = {}
    for p in current_files:
        current_map[str(p)] = _doc_fingerprint(p)
        if manifest_old.get(str(p)) != current_map[str(p)]:
            new_or_changed.append(p)
    for old_path in manifest_old.keys():
        if old_path not in current_map:
            missing.append(old_path)
    return new_or_changed, missing, current_map


# ----------------- Index ops -----------------

def _build_index(input_files: List[Path] = None):
    _h("Building index")
    reader = SimpleDirectoryReader(
        DATA_DIR,
        recursive=True,
        required_exts=None if input_files else None,
        input_files=[str(p) for p in input_files] if input_files else None,
    )
    t0 = time.time()
    docs = reader.load_data(show_progress=True)
    index = VectorStoreIndex.from_documents(docs, show_progress=True)
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"Saved: {PERSIST_DIR}  ({_fmt_ms(time.time()-t0)})")
    return index

def _load_index():
    _h("Loading index")
    sc = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
    t0 = time.time()
    index = load_index_from_storage(sc)
    print(f"Loaded in {_fmt_ms(time.time()-t0)}")
    return index

def _incremental_update(index, to_add_paths: List[Path]):
    if not to_add_paths:
        print("No file changes detected. Nothing to update.")
        return index
    print(f"Incremental update for {len(to_add_paths)} files…")
    reader = SimpleDirectoryReader(input_files=[str(p) for p in to_add_paths])
    t0 = time.time()
    docs = reader.load_data(show_progress=True)
    if hasattr(index, "refresh_ref_docs"):
        index.refresh_ref_docs(docs, show_progress=True)
    elif hasattr(index, "insert_nodes"):
        nodes = Settings.node_parser.get_nodes_from_documents(docs)
        index.insert_nodes(nodes, show_progress=True)
    else:
        print("⚠️ Incremental API not available. Rebuilding index…")
        return _build_index()
    index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"Updated in {_fmt_ms(time.time()-t0)}")
    return index

def _qe_from_index(index, topk: int):
    # tighter retrieval, less junk, faster synthesis
    return index.as_query_engine(
        similarity_top_k=topk,
        response_mode="compact",
        node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.4)],
    )

def _pretty_print_response(resp, pretty=False, answer_only=False):
    if answer_only:
        print(str(resp))
        return
    if not pretty:
        print(resp)
        return
    try:
        from llama_index.core.response.schema import Response
        if isinstance(resp, Response):
            _h("Answer")
            print(str(resp))
            srcs = []
            for s in resp.source_nodes:
                src = s.metadata.get("file_path") or s.metadata.get("source") or "unknown"
                score = getattr(s, "score", None)
                srcs.append((src, score))
            if srcs:
                _h("Sources")
                for src, score in srcs:
                    if score is None:
                        print(f"- {src}")
                    else:
                        print(f"- {src} (score={score:.3f})")
        else:
            print(resp)
    except Exception:
        print(resp)


# --------------- Fallback answer (when LLM is empty) ---------------

def _fallback_snippet_answer(index, question: str, topk: int = 5, max_chars: int = 1200) -> str:
    """If LLM returns empty, stitch together top retrieved snippets."""
    try:
        retriever = index.as_retriever(similarity_top_k=topk)
        nodes = retriever.retrieve(question)
        chunks = []
        for n in nodes:
            txt = (n.node.get_content().strip() if hasattr(n, "node") else str(n)).replace("\n", " ")
            if txt:
                chunks.append(txt)
            if sum(len(c) for c in chunks) > max_chars:
                break
        stitched = " ".join(chunks)
        return stitched[:max_chars].rstrip() or "<no relevant text found>"
    except Exception:
        return "<no relevant text found>"


# --------------- QoL tools ----------------

def _ad_hoc_single_file_query(path: str, question: str, topk: int = 5):
    docs = SimpleDirectoryReader(input_files=[path]).load_data(show_progress=False)
    idx = VectorStoreIndex.from_documents(docs, show_progress=False)
    qe = _qe_from_index(idx, topk)
    return qe.query(question), idx

def _grep_file(path: str, needle: str, context_chars: int = 160, max_hits: int = 10):
    """Fast keyword search without LLM."""
    text = ""
    try:
        if path.lower().endswith(".pdf"):
            # Try PyMuPDF
            try:
                import fitz
                with fitz.open(path) as doc:
                    text = "\n".join(page.get_text("text") for page in doc)
            except Exception:
                from pdfminer.high_level import extract_text
                text = extract_text(path) or ""
        elif path.lower().endswith(".docx"):
            import docx
            doc = docx.Document(path)
            text = "\n".join(p.text for p in doc.paragraphs)
        else:
            text = Path(path).read_text(errors="ignore", encoding="utf-8", newline="")
    except Exception as e:
        return [f"[read error] {e}"]

    out, i = [], 0
    needle_low = needle.lower()
    text_low = text.lower()
    while (i := text_low.find(needle_low, i)) != -1 and len(out) < max_hits:
        start = max(0, i - context_chars)
        end   = min(len(text), i + len(needle) + context_chars)
        out.append(text[start:end].replace("\n", " "))
        i += len(needle)
    return out or ["<no matches>"]

def _tiny_index_for_matched_files(glob_pat: str = None, regex_pat: str = None,
                                  exclude_dirs: List[str] = None, exclude_ext: List[str] = None) -> List[str]:
    candidates = _scan_files(DATA_DIR, exclude_dirs or [], exclude_ext or [])
    matched = []
    rgx = re.compile(regex_pat) if regex_pat else None
    for p in candidates:
        src = str(p)
        ok = True
        if glob_pat:
            ok = ok and fnmatch.fnmatch(src, glob_pat)
        if rgx:
            ok = ok and bool(rgx.search(src))
        if ok:
            matched.append(src)
    return matched

def _query_subset_files(question: str, files: List[str], topk: int = 5):
    if not files:
        return "<no files matched your filters>", None
    docs = SimpleDirectoryReader(input_files=files).load_data(show_progress=False)
    idx = VectorStoreIndex.from_documents(docs, show_progress=False)
    qe = _qe_from_index(idx, topk)
    return qe.query(question), idx

def _summarize_file_cached(path: str) -> str:
    os.makedirs(SUMMARY_DIR, exist_ok=True)
    out_path = os.path.join(SUMMARY_DIR, Path(path).name + ".summary.md")
    if os.path.exists(out_path):
        return out_path
    docs = SimpleDirectoryReader(input_files=[path]).load_data(show_progress=False)
    idx = VectorStoreIndex.from_documents(docs, show_progress=False)
    qe = _qe_from_index(idx, 5)
    q = "Summarize this document into 5 concise bullet points, include section names if present."
    res = qe.query(q)
    Path(out_path).write_text(str(res), encoding="utf-8")
    return out_path

def _print_list(files: List[Path]):
    if not files:
        print("(no files found)")
        return
    print(_pad("SIZE", 10), "PATH")
    for p in files:
        try:
            s = p.stat().st_size/1024
            print(_pad(f"{s:,.1f} KB", 10), str(p))
        except Exception:
            print(_pad("?",10), str(p))

def _print_stats(files: List[Path]):
    total = len(files)
    total_size = sum((p.stat().st_size for p in files if p.exists()), 0)
    by_ext = {}
    for p in files:
        by_ext[p.suffix.lower()] = by_ext.get(p.suffix.lower(), 0) + 1
    print(f"Files: {total}")
    print(f"Size:  {total_size/1024/1024:.2f} MB")
    if by_ext:
        pairs = ", ".join(f"{k}:{v}" for k,v in sorted(by_ext.items()))
        print(f"By type: {pairs}")


# --------- Duplicate & Health checks ---------

def _hash_file(path: Path, algo: str = "sha1", chunk_size: int = 1024*1024) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b: break
            h.update(b)
    return h.hexdigest()

def find_exact_duplicates(files: List[Path], algo="sha1"):
    by_hash = defaultdict(list)
    for p in files:
        try:
            h = _hash_file(p, algo=algo)
            by_hash[h].append(str(p))
        except Exception:
            pass
    return {h: paths for h, paths in by_hash.items() if len(paths) > 1}

def find_name_dupes(files: List[Path]):
    by_name = defaultdict(list)
    for p in files:
        by_name[p.name.lower()].append(str(p))
    return {n: paths for n, paths in by_name.items() if len(paths) > 1}

def check_file_health(files: List[Path]):
    report = {"errors": [], "encrypted_pdfs": [], "zero_byte": []}
    for p in files:
        try:
            if p.exists() and p.stat().st_size == 0:
                report["zero_byte"].append(str(p))
                continue
            ext = p.suffix.lower()
            if ext == ".pdf":
                try:
                    from PyPDF2 import PdfReader
                    reader = PdfReader(str(p))
                    if getattr(reader, "is_encrypted", False):
                        report["encrypted_pdfs"].append(str(p))
                        continue
                except Exception:
                    pass
                try:
                    from pdfminer_high_level import extract_text  # noqa: F401
                except Exception:
                    pass
            elif ext == ".docx":
                try:
                    import docx
                    _ = docx.Document(str(p))
                except Exception as e:
                    report["errors"].append({"path": str(p), "error": f"python-docx: {type(e).__name__}: {e}"})
            else:
                try:
                    _ = p.read_text(encoding="utf-8", errors="ignore")
                except Exception as e:
                    report["errors"].append({"path": str(p), "error": f"read_text: {type(e).__name__}: {e}"})
        except Exception as e:
            report["errors"].append({"path": str(p), "error": f"stat/open: {type(e).__name__}: {e}"})
    return report

def write_json_report(obj: dict, path: str):
    if not path:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# --------- NTSB “Top Causes” (no LLM, instant) ---------

CAUSE_HEADINGS = (
    "probable cause", "probable cause(s)", "findings", "probable causes and findings"
)

CAUSE_KEYWORDS = {
    "pilot": {"pilot","pilots","decision","judgment","control","procedure","procedures"},
    "weather": {"weather","visibility","wind","gust","icing","crosswind","thunderstorm"},
    "engine": {"engine","powerplant","power","cylinder","compressor","turbine"},
    "fuel": {"fuel","starvation","exhaustion","contamination"},
    "maintenance": {"maintenance","overhaul","repair","inspection","improper","incorrect"},
    "gear/flaps": {"gear","landing","flap","retraction","extension","selector"},
    "runway/approach": {"approach","final","runway","landing","flare","touchdown"},
    "training": {"training","instructor","check","procedure","proficiency"},
    "ATC/communication": {"atc","clearance","communication","radio"},
}

def _extract_text_from_pdf(path: str) -> str:
    # Try PyMuPDF first (fast & quiet)
    try:
        import fitz
        text_parts = []
        with fitz.open(path) as doc:
            for page in doc:
                text_parts.append(page.get_text("text"))
        return "\n".join(text_parts)
    except Exception:
        pass
    # Fallback: pdfminer
    try:
        from pdfminer.high_level import extract_text
        return extract_text(path) or ""
    except Exception:
        return ""

def _extract_cause_blocks(text: str) -> str:
    lines = [l.strip() for l in text.splitlines()]
    out = []
    capture = False
    for ln in lines:
        low = ln.lower()
        if any(h in low for h in CAUSE_HEADINGS):
            capture = True
            out.append(ln)
            continue
        if capture:
            if not ln or ln.is_upper():
                capture = False
            else:
                out.append(ln)
    return "\n".join(out)

def _normalize_for_counting(s: str) -> list:
    s = s.lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    toks = [t for t in s.split() if t and t not in {"the","a","an","to","of","and","or","for","by","with","on","in","at"}]
    return toks

def _score_causes(tokens: list) -> collections.Counter:
    c = collections.Counter()
    tokset = set(tokens)
    for label, kw in CAUSE_KEYWORDS.items():
        hits = tokset & kw
        if hits:
            c[label] += len(hits)
    return c

def ntsb_top_causes(n: int, data_dir: str, exclude_dirs=None, exclude_ext=None):
    files = _scan_files(data_dir, exclude_dirs or [], exclude_ext or [])
    pdfs = [str(p) for p in files if p.suffix.lower() == ".pdf"]
    total = collections.Counter()
    seen = 0
    for p in pdfs:
        try:
            txt = _extract_text_from_pdf(p)
            blk = _extract_cause_blocks(txt)
            toks = _normalize_for_counting(blk)
            total += _score_causes(toks)
            seen += 1
        except Exception:
            continue
    return total.most_common(n), seen, len(pdfs)


# ---------------- CLI ----------------

def _build_cli():
    p = argparse.ArgumentParser(description="Index & query your local corpus with LlamaIndex")

    # LLM selection
    p.add_argument("--llm", type=str, default="mock", help="mock | openai | ollama")
    p.add_argument("--openai-model", type=str, default="gpt-4o-mini")
    p.add_argument("--ollama-model", type=str, default="llama3:8b")

    # Actions
    p.add_argument("--query", type=str, help="Natural language query")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--pretty", action="store_true")
    p.add_argument("--answer-only", action="store_true", help="Only print final answer (hide context)")
    p.add_argument("--no-sanity-query", action="store_true", help="Skip the demo query at the end")

    # FAST / STRICT LOAD
    p.add_argument("--fast", action="store_true", help="If index exists, load it and skip scans/manifest checks")
    p.add_argument("--load-only", action="store_true",
                   help="Load persisted index only; fail fast if it doesn't exist")

    # Single-file tools
    p.add_argument("--file", type=str, help="Query only this file (ad-hoc, no touching main index)")
    p.add_argument("--grep", type=str, help="Keyword grep inside a file (no LLM)")
    p.add_argument("--summarize-file", type=str, help="Generate & cache a quick summary for one file")

    # Subset filter (tiny temp index of matched files)
    p.add_argument("--filter-name", type=str, help="Only query files matching this glob (e.g. *audit*2024*.pdf)")
    p.add_argument("--filter-regex", type=str, help="Only query files matching this regex")

    # Introspection / control
    p.add_argument("--list", action="store_true", help="List discoverable files under DATA_DIR")
    p.add_argument("--stats", action="store_true", help="Show corpus stats")
    p.add_argument("--dry-run", action="store_true", help="Show what would change (no write)")
    p.add_argument("--rebuild", action="store_true", help="Force full rebuild of index")

    # Ignore rules
    p.add_argument("--exclude-dirs", type=str, default="", help="Comma-separated dir names to skip")
    p.add_argument("--exclude-ext", type=str, default="", help="Comma-separated extensions to skip (e.g. .png,.jpg)")

    # Duplicates & health checks
    p.add_argument("--find-duplicates", action="store_true", help="Find exact duplicate files by content hash")
    p.add_argument("--find-name-dupes", action="store_true", help="Find duplicate filenames across folders")
    p.add_argument("--check-files", action="store_true", help="Scan for unreadable/corrupt/encrypted/empty files")
    p.add_argument("--error-report", type=str, default="", help="Write JSON report (errors/dupes) to this path")

    # NTSB special
    p.add_argument("--ntsb-top-causes", type=int, metavar="N",
                   help="Scan reports and print the top N most common causes (no LLM)")

    return p.parse_args()


# ---------------- Main ----------------

def main():
    args = _build_cli()
    configure_llm(args.llm, args.openai_model, args.ollama_model)

    # Strict: never build; bail if missing
    if args.load_only and not _persist_exists():
        print("Index not found. Run once with --rebuild to create it.")
        return

    ex_dirs = [s for s in args.exclude_dirs.split(",") if s.strip()]
    ex_exts = [s for s in args.exclude_ext.split(",") if s.strip()]

    # Quick tools (no big index)
    if args.grep and args.file:
        _h(f"Grep: {args.grep}")
        hits = _grep_file(args.file, args.grep)
        for i, h in enumerate(hits, 1):
            print(f"{i:02d}. {h}")
        return

    if args.summarize_file:
        _h("Summarize file")
        out = _summarize_file_cached(args.summarize_file)
        print(f"Summary cached at: {out}")
        return

    if args.list:
        _h("Files")
        files = _scan_files(DATA_DIR, ex_dirs, ex_exts)
        _print_list(files)
        return

    if args.stats:
        _h("Stats")
        files = _scan_files(DATA_DIR, ex_dirs, ex_exts)
        _print_stats(files)
        return

    if args.file and args.query:
        t0 = time.time()
        resp, idx = _ad_hoc_single_file_query(args.file, args.query, args.topk)
        text = str(resp).strip() or _fallback_snippet_answer(idx, args.query, args.topk)
        _pretty_print_response(text if args.answer_only else resp, args.pretty, args.answer_only)
        print(f"\n⏱ {_fmt_ms(time.time()-t0)}")
        return

    if (args.filter_name or args.filter_regex) and args.query:
        _h("Subset query")
        matched = _tiny_index_for_matched_files(args.filter_name, args.filter_regex, ex_dirs, ex_exts)
        print(f"Matched {len(matched)} file(s).")
        t0 = time.time()
        resp, tmp_idx = _query_subset_files(args.query, matched, args.topk)
        text = str(resp).strip() or (_fallback_snippet_answer(tmp_idx, args.query, args.topk) if tmp_idx else "<no files>")
        _pretty_print_response(text if args.answer_only else resp, args.pretty, args.answer_only)
        print(f"\n⏱ {_fmt_ms(time.time()-t0)}")
        return

    # Instant stats without LLM (your use case)
    if args.ntsb_top_causes:
        _h("NTSB Top Causes")
        top, seen, total = ntsb_top_causes(args.ntsb_top_causes, DATA_DIR, ex_dirs, ex_exts)
        print(f"Top {args.ntsb_top_causes} causes (from {seen}/{total} PDFs):")
        for i,(label,count) in enumerate(top,1):
            print(f"{i}. {label}  ({count})")
        return

    # FAST / LOAD-ONLY path: minimal overhead if index exists
    if (args.fast or args.load_only) and _persist_exists():
        index = _load_index()
        if args.query:
            t0 = time.time()
            qe = _qe_from_index(index, args.topk)
            resp = qe.query(args.query)
            out = str(resp).strip() or _fallback_snippet_answer(index, args.query, args.topk)
            if args.answer_only:
                print(out)
            else:
                _pretty_print_response(resp, args.pretty, args.answer_only)
            print(f"\n⏱ {_fmt_ms(time.time()-t0)}")
        elif not args.no_sanity_query:
            qe = _qe_from_index(index, 5)
            print(qe.query("Give a 1-sentence summary of this corpus."))
        return

    # Normal path (first build or update)
    t0_all = time.time()
    os.makedirs(PERSIST_DIR, exist_ok=True)
    files = _scan_files(DATA_DIR, ex_dirs, ex_exts)

    # Duplicate & health checks
    if args.find_name_dupes:
        _h("Duplicate filenames")
        name_dupes = find_name_dupes(files)
        if not name_dupes:
            print("None.")
        else:
            for name, paths in name_dupes.items():
                print(f"\n{name}")
                for p in paths:
                    print(f"  - {p}")
        if args.error_report:
            write_json_report({"name_duplicates": name_dupes}, args.error_report)
        return

    if args.find_duplicates:
        _h("Exact duplicates")
        dupes = find_exact_duplicates(files, algo="sha1")
        if not dupes:
            print("None.")
        else:
            for h, paths in dupes.items():
                print(f"\n{h}")
                for p in paths:
                    print(f"  - {p}")
        if args.error_report:
            write_json_report({"hash_duplicates": dupes}, args.error_report)
        return

    if args.check_files:
        _h("File health check")
        health = check_file_health(files)
        print(f"Zero-byte: {len(health['zero_byte'])}")
        print(f"Encrypted PDFs: {len(health['encrypted_pdfs'])}")
        print(f"Read errors: {len(health['errors'])}")
        if args.error_report:
            write_json_report(health, args.error_report)
            print(f"\nWrote report to: {args.error_report}")
        return

    if args.dry_run:
        _h("Dry run")
        manifest_old = _load_manifest()
        to_add, missing, current_map = _changed_files(manifest_old, files)
        print(f"New/changed: {len(to_add)}")
        print(f"Removed:     {len(missing)}")
        for p in to_add[:10]:
            print(f"  + {p}")
        for p in missing[:10]:
            print(f"  - {p}")
        print("(showing up to 10 in each category)")
        return

    if args.rebuild and os.path.isdir(PERSIST_DIR):
        _h("Rebuild")
        print("Removing persisted index directory…")
        shutil.rmtree(PERSIST_DIR, ignore_errors=True)

    manifest_old = _load_manifest()
    to_add, missing, current_map = _changed_files(manifest_old, files)

    if _persist_exists():
        index = _load_index()
        if to_add or missing:
            print(f"Detected {len(to_add)} new/changed, {len(missing)} removed.")
            index = _incremental_update(index, to_add)
        else:
            print("Index is up to date.")
    else:
        index = _build_index()

    _save_manifest(current_map)

    if args.query:
        t0 = time.time()
        qe = _qe_from_index(index, args.topk)
        resp = qe.query(args.query)
        out = str(resp).strip() or _fallback_snippet_answer(index, args.query, args.topk)
        if args.answer_only:
            print(out)
        else:
            _pretty_print_response(resp, args.pretty, args.answer_only)
        print(f"\n⏱ {_fmt_ms(time.time()-t0)}")
    else:
        if not args.no_sanity_query:
            qe = _qe_from_index(index, 5)
            print(qe.query("Give a 1-sentence summary of this corpus."))

    print(f"\n✅ All done in {_fmt_ms(time.time()-t0_all)}")

if __name__ == "__main__":
    main()

# --- helper for API imports ---
def get_query_engine_for_api(llm: str = "mock", fast: bool = True, topk: int = 5):
    # adjust these to match how you construct your engine internally
    global query_engine
    try:
        return query_engine
    except NameError:
        # If your script builds the engine inside main(), replicate that here
        # or call the builder you use for CLI flags.
        raise RuntimeError("query_engine is not initialized. Start from CLI once or add your builder here.")
    
