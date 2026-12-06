# Local RAG

Tanya jawab dengan dokumenmu sendiri (PDF / Markdown / TXT) memakai **model lokal**
via [Ollama](https://ollama.com). Hanya standard library Python.

## Cara kerja

```
dokumen ──► ekstraksi teks ──► potongan (chunk) ──► indeks TF-IDF + embedding (JSON)
                                                     │
pertanyaan ──► cari potongan paling relevan ◄────────┘   (hybrid: embedding 70% + TF-IDF 30%)
                    │
                    ▼
        model lokal (Ollama) menjawab berdasarkan konteks
```

Embedding:
- `index --embed` mencoba **embedding Ollama** dulu; jika server Ollama tidak mendukungnya,
  otomatis memakai **embedding lokal subword** (hash n-gram karakter, gaya fastText mini,
  512 dimensi) yang menangkap kemiripan kata berimbuhan Indonesia (memasak ~ masakan)
  tanpa perlu model/GPU.
- Tanpa embedding pun tetap berguna (retrieval TF-IDF).

Tanpa model LLM, tetap berguna: menampilkan potongan dokumen paling relevan.

## Pemakaian

```powershell
# 1. indeks folder dokumen (rekursif) - dengan embedding untuk pencarian lebih pintar
python rag.py index "C:\Users\tama\Documents\catatan" --embed

# 2. bertanya
python rag.py ask "berapa anggaran proyek?"

# tanpa model LLM (hanya potongan relevan)
python rag.py ask "resep nasi goreng" --no-llm

# paksa pencarian TF-IDF (tanpa embedding)
python rag.py ask "resep nasi goreng" --no-embed

# lihat isi indeks
python rag.py list
```

Opsi:

| Opsi | Arti |
| --- | --- |
| `--db rag_index.json` | lokasi file indeks |
| `--top 5` | jumlah potongan konteks |
| `--model qwen2.5-coder:1.5b` | model Ollama (default: model pertama yang terpasang) |
| `--ollama http://127.0.0.1:11434` | alamat server Ollama |
| `--no-llm` | tanpa model, tampilkan potongan teks |

## Format dokumen

- `.md .txt .markdown .rst .log .json .csv` - langsung didukung
- `.pdf` - butuh `pip install pypdf` (atau PyPDF2). Tanpa itu PDF dilewati dengan peringatan.

## Sudah diuji

- Indeks 3 dokumen contoh (MD, TXT, PDF) - 3 potongan.
- Pertanyaan "cara membuat nasi goreng" → potongan `resep.txt`; pertanyaan anggaran → teks dari `laporan.pdf` (ekstraksi PDF berjalan).
- Jawaban model lokal `qwen2.5-coder:1.5b` lewat Ollama berhasil; pertanyaan di luar dokumen dijawab "tidak ada yang cocok".
- `index --embed` di mesin ini: Ollama 0.40.18 tidak mendukung embeddings → otomatis memakai subword lokal (512 dimensi).
- Query "masakan rendang": TF-IDF 0.303 → hybrid 1.000 untuk dokumen berisi "memasak rendang"; query resep tetap menempatkan `resep.txt` di atas.

## Batasan

- Embedding subword menangkap kemiripan bentuk kata, **bukan makna penuh** - "mobil" tidak akan cocok dengan "kendaraan". Untuk embedding semantik sejati, gunakan model embedding (mis. `nomic-embed-text`) bila build Ollama-mu mendukung embeddings.
- Build Ollama 0.40.18 di mesin ini tidak menyediakan endpoint embeddings; jalur Ollama tetap disiapkan untuk build lain.
- Indeks disimpan sebagai JSON biasa; embedding 512 dimensi membesarkan file (~5-10 KB per potongan). Cocok untuk ribuan potongan, bukan jutaan.
- Model LLM kecil bisa menjawab kurang lengkap; kualitas jawaban tergantung model yang dipasang.
