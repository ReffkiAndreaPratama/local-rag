#!/usr/bin/env python3
"""
Web UI untuk Local RAG - tanya dokumen dari HP/PC.

Jalankan di PC:
  python rag_server.py                 # port 8753, memakai rag_index.json
  RAG_DB=catatan_index.json PORT=8754 python rag_server.py

Butuh indeks dari:  python rag.py index <folder>
Model lokal (Ollama) dipakai bila tersedia; jika tidak, ditampilkan potongan relevan.
"""
import json
import os
import sys
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import rag

HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(HERE, 'web')
DB_PATH = os.environ.get('RAG_DB', os.path.join(HERE, 'rag_index.json'))
PORT = int(os.environ.get('PORT', '8753'))
OLLAMA = os.environ.get('OLLAMA_URL', rag.DEFAULT_OLLAMA)

MIME = {'.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8',
        '.js': 'application/javascript; charset=utf-8', '.svg': 'image/svg+xml'}


def load_current_index():
    try:
        return rag.load_index(DB_PATH)
    except FileNotFoundError:
        return None
    except (ValueError, OSError) as err:
        print('Indeks tidak terbaca: %s' % err, file=sys.stderr)
        return None


def answer(question):
    index = load_current_index()
    if index is None:
        return {'ok': False, 'message': 'Indeks belum ada. Jalankan dulu: python rag.py index <folder>'}

    hits = rag.search(index, question, top=5, use_embed=True, ollama_base=OLLAMA)
    if not hits:
        return {'ok': False, 'message': 'Tidak ada bagian dokumen yang cocok dengan pertanyaan.'}

    result = {
        'ok': True,
        'question': question,
        'answer': '',
        'model': '',
        'hits': [{'file': ch['file'], 'score': round(score, 4), 'text': ch['text'][:600]} for score, ch in hits],
        'sources': sorted({ch['file'] for _, ch in hits}),
    }

    models = rag.ollama_models(OLLAMA)
    if models:
        try:
            text = rag.ollama_generate(OLLAMA, models[0], rag.build_prompt(question, hits))
            if text:
                result['answer'] = text
                result['model'] = models[0]
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            result['modelError'] = str(err)
    else:
        result['modelError'] = 'Ollama tidak tersedia - menampilkan potongan dokumen.'

    if not result['answer']:
        result['answer'] = hits[0][1]['text'][:800]
        result['extractive'] = True
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = 'LocalRAGWeb/1.0'

    def log_message(self, fmt, *args):
        sys.stderr.write('%s - %s\n' % (self.address_string(), fmt % args))

    def _send(self, code, body=b'', ctype='application/json; charset=utf-8'):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except OSError:
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode('utf-8'))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/docs':
            index = load_current_index()
            if index is None:
                self._json({'ok': False, 'message': 'Indeks belum ada'})
                return
            self._json({'ok': True, 'files': index.get('files', []), 'chunks': index.get('n', 0),
                        'folder': index.get('folder', '')})
            return
        if path == '/api/info':
            models = rag.ollama_models(OLLAMA)
            self._json({'ok': True, 'models': models, 'db': DB_PATH})
            return

        if path == '/':
            path = '/index.html'
        rel = path.lstrip('/')
        full = os.path.abspath(os.path.join(WEB_DIR, rel))
        if os.path.commonpath([full, WEB_DIR]) != WEB_DIR or not os.path.isfile(full):
            self._send(404, b'Not found', 'text/plain; charset=utf-8')
            return
        ext = os.path.splitext(full)[1].lower()
        with open(full, 'rb') as fh:
            body = fh.read()
        self._send(200, body, MIME.get(ext, 'application/octet-stream'))

    def do_POST(self):
        path = urlparse(self.path).path
        if path != '/api/ask':
            self._json({'ok': False, 'message': 'Tidak ada'}, 404)
            return
        try:
            length = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length else b''
        try:
            payload = json.loads(raw.decode('utf-8')) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._json({'ok': False, 'message': 'Body bukan JSON valid'}, 400)
            return
        question = str(payload.get('question', '')).strip()
        if not question:
            self._json({'ok': False, 'message': 'Pertanyaan kosong'}, 400)
            return
        try:
            self._json(answer(question))
        except Exception as err:  # noqa: BLE001
            self._json({'ok': False, 'message': str(err)}, 500)


def main():
    server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
    print('Local RAG web siap: http://<IP-PC>:%d/' % PORT)
    print('  indeks: %s' % DB_PATH)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
