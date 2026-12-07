#!/usr/bin/env python3
"""
RAG dokumen lokal - indeks PDF/MD/TXT lalu tanya jawab dengan model lokal (Ollama).

Hanya standard library. PDF butuh pypdf (opsional):  pip install pypdf
Model lokal dipakai lewat Ollama (http://127.0.0.1:11434) bila tersedia;
kalau tidak ada, jawaban ditampilkan ekstraktif (potongan teks paling relevan).

Pemakaian:
  python rag.py index <folder>
  python rag.py ask "pertanyaan"
  python rag.py ask "pertanyaan" --no-llm
  python rag.py list
"""
import argparse
import fnmatch
import json
import math
import os
import re
import sys
import urllib.request
import zlib
from collections import Counter
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB = os.path.join(HERE, 'rag_index.json')
DEFAULT_OLLAMA = os.environ.get('OLLAMA_URL', 'http://127.0.0.1:11434')
__version__ = '1.0.0'

TEXT_EXTS = {'.md', '.txt', '.markdown', '.rst', '.log', '.json', '.csv'}
PDF_EXTS = {'.pdf'}

STOPWORDS = {
    # Indonesia
    'yang', 'dan', 'di', 'ke', 'dari', 'untuk', 'dengan', 'pada', 'adalah', 'itu', 'ini',
    'atau', 'juga', 'akan', 'tidak', 'bisa', 'dalam', 'oleh', 'sebagai', 'karena', 'agar',
    'kalau', 'jika', 'sudah', 'belum', 'ada', 'saat', 'setelah', 'sebelum', 'lebih',
    # Inggris
    'the', 'a', 'an', 'of', 'to', 'in', 'on', 'for', 'and', 'or', 'is', 'are', 'was',
    'with', 'as', 'by', 'at', 'from', 'that', 'this', 'it', 'be', 'not', 'can',
}


# ------------------------------------------------------------------ ekstraksi teks
def extract_text(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in PDF_EXTS:
        return extract_pdf(path)
    with open(path, 'rb') as fh:
        raw = fh.read()
    for enc in ('utf-8-sig', 'utf-8', 'cp1252', 'latin-1'):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode('utf-8', 'replace')


def extract_pdf(path):
    reader_cls = None
    try:
        from pypdf import PdfReader  # type: ignore
        reader_cls = PdfReader
    except ImportError:
        try:
            from PyPDF2 import PdfReader  # type: ignore
            reader_cls = PdfReader
        except ImportError:
            print('Peringatan: PDF dilewati (%s) - pasang pypdf: pip install pypdf' % os.path.basename(path), file=sys.stderr)
            return ''
    reader = reader_cls(path)
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or '')
        except Exception:  # noqa: BLE001
            continue
    return '\n'.join(pages)


def iter_docs(folder):
    # load .ragignore if exists
    ignore_patterns = []
    ignore_file = os.path.join(folder, '.ragignore')
    if os.path.exists(ignore_file):
        try:
            with open(ignore_file, 'r', encoding='utf-8') as fh:
                for line in fh:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        ignore_patterns.append(line)
        except Exception:
            pass
    for base, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.') and d != '__pycache__' and d != 'node_modules')
        # filter dirs by ignore patterns
        kept_dirs = []
        for d in dirs:
            rel_dir = os.path.relpath(os.path.join(base, d), folder).replace('\\', '/')
            skip = False
            for pat in ignore_patterns:
                if fnmatch.fnmatch(rel_dir, pat) or fnmatch.fnmatch(rel_dir + '/', pat) or fnmatch.fnmatch(d, pat):
                    skip = True
                    break
            if not skip:
                kept_dirs.append(d)
        dirs[:] = kept_dirs
        for name in sorted(files):
            ext = os.path.splitext(name)[1].lower()
            if ext in TEXT_EXTS or ext in PDF_EXTS:
                rel = os.path.relpath(os.path.join(base, name), folder).replace('\\', '/')
                skip = False
                for pat in ignore_patterns:
                    if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat):
                        skip = True
                        break
                if not skip:
                    yield os.path.join(base, name)


# ------------------------------------------------------------------ chunking & indeks
def chunk_text(text, size=900, overlap=150):
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        # usahakan potong di batas baris/kalimat
        if end < len(text):
            cut = max(text.rfind('\n', start + size // 2, end), text.rfind('. ', start + size // 2, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def tokenize(text):
    tokens = re.findall(r'[0-9a-zA-ZÀ-ÿ]+', text.lower())
    return [t for t in tokens if len(t) >= 2 and t not in STOPWORDS]


EMBED_DIMS = 512


def _stable_hash(text):
    return zlib.crc32(text.encode('utf-8')) & 0xffffffff


def local_embed(text, dims=EMBED_DIMS):
    """Embedding lokal tanpa model: hash n-gram karakter (gaya fastText mini).

    Menangkap kemiripan morfologi/typo bahasa Indonesia (memasak ~ masakan),
    tanpa butuh GPU atau server. Bukan embedding semantik penuh.
    """
    vec = [0.0] * dims
    for token in re.findall(r'[0-9a-zA-ZÀ-ÿ]+', text.lower()):
        padded = '_' + token + '_'
        grams = [token]
        for n in (3, 4, 5):
            for i in range(len(padded) - n + 1):
                grams.append(padded[i:i + n])
        for gram in grams:
            h = _stable_hash(gram)
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[h % dims] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm:
        vec = [round(v / norm, 4) for v in vec]
    return vec


def build_index(folder, db_path, embed=None, incremental=True):
    folder_abs = os.path.abspath(folder)
    old = None
    old_by_path = {}
    if incremental and os.path.exists(db_path):
        try:
            old = load_index(db_path)
            if os.path.abspath(old.get('folder', '')) == folder_abs:
                for f in old.get('files', []):
                    old_by_path[f['path']] = f
        except Exception:
            old = None
            old_by_path = {}

    files = []
    chunks = []
    # collect current files
    current_paths = set()
    for path in iter_docs(folder):
        rel = os.path.relpath(path, folder)
        current_paths.add(rel)
        try:
            st = os.stat(path)
        except OSError:
            continue
        mtime = int(st.st_mtime)
        size = int(st.st_size)
        oldf = old_by_path.get(rel)
        need_rebuild = True
        if oldf and oldf.get('mtime') == mtime and oldf.get('size') == size:
            # reuse chunks from old
            need_rebuild = False
        if not need_rebuild and old:
            # copy chunks for this file
            file_chunks = [dict(ch) for ch in old.get('chunks', []) if ch.get('file') == rel]
            if not file_chunks:
                need_rebuild = True
            else:
                files.append({'path': rel, 'chunks': len(file_chunks), 'mtime': mtime, 'size': size})
                chunks.extend(file_chunks)
                continue
        # rebuild this file
        try:
            text = extract_text(path)
        except Exception as err:  # noqa: BLE001
            print('Gagal membaca %s: %s' % (path, err), file=sys.stderr)
            continue
        if not text.strip():
            continue
        pieces = chunk_text(text)
        files.append({'path': rel, 'chunks': len(pieces), 'mtime': mtime, 'size': size})
        for i, piece in enumerate(pieces):
            tokens = tokenize(piece)
            if not tokens:
                continue
            chunks.append({
                'file': rel,
                'pos': i,
                'text': piece,
                'tf': dict(Counter(tokens)),
                'len': len(tokens),
            })

    # If incremental, we already included reused chunks for unchanged files.
    # Remove embeddings? embeddings depend on embed type; if embed settings changed, easier to recompute all.
    embed_type = None
    embed_model = None
    embed_dims = None
    if embed and chunks:
        if embed.get('type') == 'ollama':
            embed_type = 'ollama'
            embed_model = embed['model']
        else:
            embed_type = 'local'
            embed_dims = EMBED_DIMS
        # If old had different embed type, recompute all; simple approach: recompute all for simplicity
        recompute_embed = True
        if old and old.get('embed_type') == embed_type:
            if embed_type == 'ollama' and old.get('embed_model') == embed_model:
                recompute_embed = False
            if embed_type == 'local':
                recompute_embed = False
        if recompute_embed:
            if embed_type == 'ollama':
                print('Membuat embedding %d potongan dengan %s…' % (len(chunks), embed_model), file=sys.stderr)
                batch_size = 16
                try:
                    for start in range(0, len(chunks), batch_size):
                        batch = chunks[start:start + batch_size]
                        vectors = ollama_embed(embed['base'], embed_model, [c['text'] for c in batch])
                        for ch, vec in zip(batch, vectors):
                            ch['emb'] = vec
                except Exception as err:  # noqa: BLE001
                    print('Peringatan: embedding gagal (%s) - indeks disimpan tanpa embedding.' % err, file=sys.stderr)
                    for ch in chunks:
                        ch.pop('emb', None)
                    embed_type = None
                    embed_model = None
            else:
                print('Membuat embedding lokal %d potongan (%d dimensi)…' % (len(chunks), embed_dims), file=sys.stderr)
                for ch in chunks:
                    ch['emb'] = local_embed(ch['text'], embed_dims)
        else:
            # reuse embeddings if present
            pass

    df = Counter()
    for ch in chunks:
        for term in ch['tf']:
            df[term] += 1

    index = {
        'version': 2,
        'created': datetime.now().isoformat(timespec='seconds'),
        'folder': folder_abs,
        'files': files,
        'n': len(chunks),
        'df': dict(df),
        'embed_type': embed_type,
        'embed_model': embed_model,
        'embed_dims': embed_dims,
        'chunks': chunks,
    }
    with open(db_path, 'w', encoding='utf-8') as fh:
        json.dump(index, fh, ensure_ascii=False)
    return index


def load_index(db_path):
    with open(db_path, 'r', encoding='utf-8-sig') as fh:
        return json.load(fh)


def idf(index, term):
    n = index['n'] or 1
    df = index['df'].get(term, 0)
    return math.log((1 + n) / (1 + df)) + 1


def score_chunk(index, query_terms, ch):
    dot = 0.0
    q_norm = 0.0
    for term, qtf in Counter(query_terms).items():
        w = qtf * idf(index, term)
        q_norm += w * w
        dot += w * (ch['tf'].get(term, 0) * idf(index, term))
    if dot == 0 or q_norm == 0:
        return 0.0
    d_norm = math.sqrt(sum((tf * idf(index, t)) ** 2 for t, tf in ch['tf'].items())) or 1.0
    return dot / (math.sqrt(q_norm) * d_norm)


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return 0.0
    return dot / (na * nb)


def query_embedding(index, question, ollama_base):
    embed_type = index.get('embed_type')
    if embed_type == 'local':
        return local_embed(question, index.get('embed_dims') or EMBED_DIMS)
    if embed_type == 'ollama' and ollama_base:
        return ollama_embed(ollama_base, index['embed_model'], [question])[0]
    return None


def search(index, question, top=5, use_embed=True, ollama_base=None):
    """Hybrid: skor embedding (70%) + TF-IDF (30%) bila embedding tersedia."""
    chunks = index['chunks']
    terms = tokenize(question)
    tf_scores = [score_chunk(index, terms, ch) for ch in chunks]

    q_emb = None
    if use_embed:
        try:
            q_emb = query_embedding(index, question, ollama_base)
        except Exception as err:  # noqa: BLE001
            print('(Embedding pertanyaan gagal: %s - memakai TF-IDF)' % err, file=sys.stderr)

    if q_emb:
        cos_scores = [cosine(q_emb, ch['emb']) if ch.get('emb') else 0.0 for ch in chunks]
        max_cos = max(cos_scores) or 1.0
        max_tf = max(tf_scores) or 1.0
        scores = [0.7 * (c / max_cos) + 0.3 * (t / max_tf) for c, t in zip(cos_scores, tf_scores)]
    else:
        scores = tf_scores

    scored = [(s, ch) for s, ch in zip(scores, chunks) if s > 0]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:top]


# ------------------------------------------------------------------ Ollama
def ollama_models(base):
    try:
        with urllib.request.urlopen(base.rstrip('/') + '/api/tags', timeout=3) as resp:
            data = json.loads(resp.read().decode('utf-8'))
        return [m.get('name', '') for m in data.get('models', []) if m.get('name')]
    except Exception:  # noqa: BLE001
        return []


def ollama_generate(base, model, prompt, timeout=180):
    payload = json.dumps({'model': model, 'prompt': prompt, 'stream': False, 'options': {'temperature': 0.2}}).encode('utf-8')
    req = urllib.request.Request(base.rstrip('/') + '/api/generate', data=payload,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    return (data.get('response') or '').strip()


def ollama_embed(base, model, texts, timeout=120):
    """Embedding via /api/embed (Ollama dengan dukungan embeddings)."""
    payload = json.dumps({'model': model, 'input': texts}).encode('utf-8')
    req = urllib.request.Request(base.rstrip('/') + '/api/embed', data=payload,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    embeddings = data.get('embeddings') or []
    if len(embeddings) != len(texts):
        raise RuntimeError('jumlah embedding tidak cocok (%d vs %d)' % (len(embeddings), len(texts)))
    return embeddings


def pick_embed_model(base, preferred=''):
    """Pilih model embedding: argumen, env, model ber-nama 'embed', atau model pertama."""
    if preferred:
        return preferred
    env = os.environ.get('RAG_EMBED_MODEL', '')
    if env:
        return env
    models = ollama_models(base)
    for name in models:
        if 'embed' in name.lower():
            return name
    return models[0] if models else ''


def build_prompt(question, hits):
    context = '\n\n'.join('[%d] %s\n%s' % (i + 1, ch['file'], ch['text']) for i, (_, ch) in enumerate(hits))
    return (
        'Kamu asisten yang menjawab HANYA berdasarkan konteks dokumen di bawah. '
        'Jawab singkat dalam bahasa Indonesia. Jika jawabannya tidak ada di konteks, '
        'katakan "Tidak ditemukan di dokumen".\n\n'
        'KONTEKS:\n' + context + '\n\n'
        'PERTANYAAN: ' + question + '\n\nJAWABAN:'
    )


# ------------------------------------------------------------------ perintah
def cmd_index(args):
    embed = None
    if args.embed:
        model = pick_embed_model(args.ollama, args.embed_model)
        if model:
            try:
                ollama_embed(args.ollama, model, ['tes'])
                embed = {'type': 'ollama', 'base': args.ollama, 'model': model}
            except Exception as err:  # noqa: BLE001
                print('Ollama tidak bisa membuat embedding (%s).' % err, file=sys.stderr)
        if embed is None:
            print('Memakai embedding lokal subword (tanpa model).', file=sys.stderr)
            embed = {'type': 'local'}
    incremental = not getattr(args, 'full', False)
    index = build_index(args.folder, args.db, embed, incremental=incremental)
    print('Indeks dibuat: %s' % args.db)
    print('  %d file, %d potongan teks' % (len(index['files']), index['n']))
    if index.get('embed_type') == 'ollama':
        print('  embedding: Ollama (%s)' % index['embed_model'])
    elif index.get('embed_type') == 'local':
        print('  embedding: lokal subword (%d dimensi)' % (index.get('embed_dims') or EMBED_DIMS))
    for f in index['files']:
        print('  - %s (%d)' % (f['path'], f.get('chunks', 0)))


def cmd_ask(args):
    index = load_index(args.db)
    hits = search(index, args.question, top=args.top,
                  use_embed=not args.no_embed, ollama_base=args.ollama)
    if not hits:
        print('Tidak ada bagian dokumen yang cocok dengan pertanyaan.')
        return 1

    answered = False
    if not args.no_llm:
        models = [args.model] if args.model else ollama_models(args.ollama)
        if models:
            try:
                answer = ollama_generate(args.ollama, models[0], build_prompt(args.question, hits))
                if answer:
                    print(answer)
                    print()
                    answered = True
            except Exception as err:  # noqa: BLE001
                print('(Model lokal tidak merespons: %s)' % err, file=sys.stderr)
        else:
            print('(Ollama tidak tersedia - menampilkan potongan teks paling relevan)', file=sys.stderr)

    if not answered:
        print('Bagian paling relevan dari dokumen:')
        for i, (score, ch) in enumerate(hits, 1):
            excerpt = ch['text'][:400].replace('\n', ' ')
            print('\n[%d] %s (skor %.3f)\n%s' % (i, ch['file'], score, excerpt))

    print('\nSumber:')
    seen = set()
    for _, ch in hits:
        if ch['file'] in seen:
            continue
        seen.add(ch['file'])
        print('  [%d] %s' % (len(seen), ch['file']))
    return 0


def cmd_list(args):
    index = load_index(args.db)
    print('Indeks : %s' % args.db)
    print('Folder : %s' % index.get('folder', '?'))
    print('Dibuat : %s' % index.get('created', '?'))
    print('Isi    : %d file, %d potongan' % (len(index['files']), index['n']))
    if index.get('embed_type') == 'ollama':
        print('Embedding: ya (Ollama %s)' % index['embed_model'])
    elif index.get('embed_type') == 'local':
        print('Embedding: ya (lokal subword, %d dimensi)' % (index.get('embed_dims') or EMBED_DIMS))
    else:
        print('Embedding: tidak (retrieval TF-IDF)')
    for f in index['files']:
        print('  - %s (%d)' % (f['path'], f['chunks']))


def main():
    parser = argparse.ArgumentParser(description='RAG dokumen lokal')
    parser.add_argument('--db', default=DEFAULT_DB, help='file indeks JSON')
    parser.add_argument('--version', action='version', version='local-rag ' + __version__)
    sub = parser.add_subparsers(dest='command', required=True)

    p_index = sub.add_parser('index', help='indeks folder dokumen')
    p_index.add_argument('folder')
    p_index.add_argument('--embed', action='store_true', help='buat embedding (Ollama bila didukung, jika tidak subword lokal)')
    p_index.add_argument('--embed-model', default='', help='model embedding (default: otomatis)')
    p_index.add_argument('--ollama', default=DEFAULT_OLLAMA)
    p_index.add_argument('--full', action='store_true', help='rebuild penuh (abaikan indeks lama)')
    p_index.set_defaults(func=cmd_index)

    p_ask = sub.add_parser('ask', help='tanya jawab dengan dokumen')
    p_ask.add_argument('question')
    p_ask.add_argument('--top', type=int, default=5)
    p_ask.add_argument('--model', default='', help='nama model Ollama (default: model pertama yang terpasang)')
    p_ask.add_argument('--ollama', default=DEFAULT_OLLAMA)
    p_ask.add_argument('--no-llm', action='store_true', help='tanpa model, tampilkan potongan relevan saja')
    p_ask.add_argument('--no-embed', action='store_true', help='paksa retrieval TF-IDF (tanpa embedding)')
    p_ask.set_defaults(func=cmd_ask)

    p_list = sub.add_parser('list', help='lihat isi indeks')
    p_list.set_defaults(func=cmd_list)

    args = parser.parse_args()
    try:
        return args.func(args)
    except FileNotFoundError as err:
        print('File tidak ditemukan: %s' % err.filename, file=sys.stderr)
        return 1
    except json.JSONDecodeError as err:
        print('Indeks rusak (%s). Jalankan ulang: index <folder>' % err, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
