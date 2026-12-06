#!/usr/bin/env python3
"""Tes mandiri local-rag (tanpa Ollama, tanpa dependensi).

Jalankan:  python -m unittest -v test_rag
       atau  python test_rag.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import rag

HERE = os.path.dirname(os.path.abspath(__file__))
RAG_PY = os.path.join(HERE, 'rag.py')


class TestTextUtilities(unittest.TestCase):
    def test_chunk_empty_text(self):
        self.assertEqual(rag.chunk_text('   \n\n  '), [])

    def test_chunk_short_text_is_one_chunk(self):
        self.assertEqual(rag.chunk_text('satu kalimat pendek'), ['satu kalimat pendek'])

    def test_chunk_long_text_respects_size(self):
        text = ('ini kalimat contoh yang cukup panjang. ' * 120)
        chunks = rag.chunk_text(text, size=100, overlap=20)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 100)
            self.assertTrue(chunk.strip())

    def test_chunk_collapses_blank_lines(self):
        chunks = rag.chunk_text('satu\n\n\n\n\ndua')
        self.assertEqual(chunks, ['satu\n\ndua'])

    def test_tokenize_removes_stopwords_and_short_tokens(self):
        self.assertEqual(rag.tokenize('yang dan the of a ab anggaran'), ['ab', 'anggaran'])

    def test_tokenize_lowercases(self):
        self.assertEqual(rag.tokenize('Anggaran PROYEK'), ['anggaran', 'proyek'])


class TestEmbedding(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(rag.local_embed('memasak rendang'), rag.local_embed('memasak rendang'))

    def test_normalized_and_sized(self):
        vec = rag.local_embed('memasak rendang')
        self.assertEqual(len(vec), rag.EMBED_DIMS)
        self.assertAlmostEqual(sum(v * v for v in vec), 1.0, places=3)

    def test_morphology_similarity_beats_unrelated(self):
        a = rag.local_embed('memasak rendang')
        b = rag.local_embed('masakan rendang')
        c = rag.local_embed('mobil balap')
        self.assertGreater(rag.cosine(a, b), rag.cosine(a, c))

    def test_empty_text_is_zero_vector(self):
        vec = rag.local_embed('')
        self.assertEqual(sum(vec), 0.0)

    def test_cosine_edge_cases(self):
        self.assertEqual(rag.cosine([0, 0], [1, 1]), 0.0)
        self.assertAlmostEqual(rag.cosine([1, 0], [1, 0]), 1.0)


class TestIndexAndSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='rag_test_')
        self.docs = os.path.join(self.tmp, 'docs')
        os.makedirs(self.docs)
        with open(os.path.join(self.docs, 'resep.txt'), 'w', encoding='utf-8') as fh:
            fh.write('Resep nasi goreng: tumis bawang, masukkan nasi, tambahkan kecap. '
                     'Cara memasak nasi goreng enak butuh api besar. Umum untuk pemula.\n')
        with open(os.path.join(self.docs, 'laporan.md'), 'w', encoding='utf-8') as fh:
            fh.write('# Laporan Proyek Alpha\n\nAnggaran proyek alpha adalah 150 juta rupiah. '
                     'Anggaran ini dipakai untuk pengembangan. Umum di perusahaan.\n')
        with open(os.path.join(self.docs, 'catatan.md'), 'w', encoding='utf-8') as fh:
            fh.write('Catatan rapat umum: jadwal berikutnya bulan depan.\n')
        self.db = os.path.join(self.tmp, 'index.json')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_build_and_load_index(self):
        index = rag.build_index(self.docs, self.db, None)
        self.assertEqual(index['version'], 2)
        self.assertEqual(len(index['files']), 3)
        self.assertGreaterEqual(index['n'], 3)
        loaded = rag.load_index(self.db)
        self.assertEqual(loaded['n'], index['n'])
        self.assertEqual(loaded['folder'], os.path.abspath(self.docs))
        self.assertIsNone(loaded['embed_type'])

    def test_search_finds_recipe(self):
        rag.build_index(self.docs, self.db, None)
        index = rag.load_index(self.db)
        hits = rag.search(index, 'resep nasi goreng', use_embed=False)
        self.assertTrue(hits)
        self.assertEqual(hits[0][1]['file'], 'resep.txt')

    def test_search_finds_budget(self):
        rag.build_index(self.docs, self.db, None)
        index = rag.load_index(self.db)
        hits = rag.search(index, 'berapa anggaran proyek alpha', use_embed=False)
        self.assertTrue(hits)
        self.assertEqual(hits[0][1]['file'], 'laporan.md')

    def test_search_no_match(self):
        rag.build_index(self.docs, self.db, None)
        index = rag.load_index(self.db)
        self.assertEqual(rag.search(index, 'kuantum fisika', use_embed=False), [])

    def test_hybrid_embedding_search(self):
        rag.build_index(self.docs, self.db, {'type': 'local'})
        index = rag.load_index(self.db)
        self.assertEqual(index['embed_type'], 'local')
        self.assertEqual(index['embed_dims'], rag.EMBED_DIMS)
        hits = rag.search(index, 'masakan nasi goreng', use_embed=True)
        self.assertTrue(hits)
        self.assertEqual(hits[0][1]['file'], 'resep.txt')

    def test_top_limits_results(self):
        rag.build_index(self.docs, self.db, None)
        index = rag.load_index(self.db)
        hits = rag.search(index, 'anggaran nasi catatan', top=1, use_embed=False)
        self.assertEqual(len(hits), 1)

    def test_idf_rare_term_higher(self):
        rag.build_index(self.docs, self.db, None)
        index = rag.load_index(self.db)
        # 'anggaran' hanya di satu dokumen; 'umum' ada di semua dokumen
        self.assertGreater(rag.idf(index, 'anggaran'), rag.idf(index, 'umum'))
        self.assertGreaterEqual(rag.idf(index, 'umum'), 1.0)

    def test_build_prompt_contains_context(self):
        hit = (0.9, {'file': 'resep.txt', 'text': 'tumis bawang'})
        prompt = rag.build_prompt('bagaimana cara menumis?', [hit])
        self.assertIn('resep.txt', prompt)
        self.assertIn('tumis bawang', prompt)
        self.assertIn('bagaimana cara menumis?', prompt)


class TestCli(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='rag_cli_')
        self.docs = os.path.join(self.tmp, 'docs')
        os.makedirs(self.docs)
        with open(os.path.join(self.docs, 'resep.txt'), 'w', encoding='utf-8') as fh:
            fh.write('Resep nasi goreng dengan kecap dan bawang.\n')
        with open(os.path.join(self.docs, 'laporan.md'), 'w', encoding='utf-8') as fh:
            fh.write('Anggaran proyek alpha 150 juta rupiah.\n')
        self.db = os.path.join(self.tmp, 'index.json')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_cli(self, *args):
        cmd = [sys.executable, RAG_PY, '--db', self.db] + list(args)
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, timeout=120, cwd=HERE)

    def test_index_ask_list(self):
        result = self.run_cli('index', self.docs)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('2 file', result.stdout)

        result = self.run_cli('ask', 'resep nasi goreng', '--no-llm', '--no-embed')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('resep.txt', result.stdout)

        result = self.run_cli('list')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('resep.txt', result.stdout)
        self.assertIn('Embedding: tidak', result.stdout)

    def test_ask_without_match_exits_1(self):
        self.run_cli('index', self.docs)
        result = self.run_cli('ask', 'kuantum fisika', '--no-llm', '--no-embed')
        self.assertEqual(result.returncode, 1)
        self.assertIn('Tidak ada bagian', result.stdout)

    def test_ask_missing_index_is_friendly(self):
        result = self.run_cli('ask', 'apa saja', '--no-llm')
        self.assertEqual(result.returncode, 1)
        self.assertIn('File tidak ditemukan', result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
