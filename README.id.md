# Local RAG

**Tanya jawab dengan dokumenmu sendiri - lokal, privat, tanpa dependensi.**

Ajukan pertanyaan tentang file PDF / Markdown / TXT-mu dan dapatkan jawaban dari model
lokal via [Ollama](https://ollama.com), dengan hybrid retrieval (embedding + TF-IDF).
Ditulis hanya dengan standard library Python - tanpa LangChain, vector database, atau cloud.

```
dokumen ──► ekstraksi teks ──► potongan (chunk) ──► indeks TF-IDF + embedding (JSON)
                                                   │
pertanyaan ──► cari potongan paling relevan ◄──────┘   (hybrid: embedding 70% + TF-IDF 30%)
                  │
                  ▼
      model lokal (Ollama) menjawab berdasarkan konteks
```

![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB)
![Dependencies: none](https://img.shields.io/badge/dependencies-none-success)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Kenapa yang ini?

- **Standard library saja.** Semuanya satu file `rag.py` - mudah dibaca, diaudit, dan diubah.
- **Hybrid retrieval yang jalan tanpa GPU.** Kalau build Ollama-mu tidak punya endpoint
  embeddings, `index --embed` otomatis memakai embedding subword lokal (hash n-gram
  karakter, 512 dimensi) yang menangkap morfologi Indonesia (`memasak` ~ `masakan`)
  tanpa model apa pun.
- **Tetap berguna tanpa LLM.** `ask --no-llm` menampilkan potongan dokumen paling relevan -
  mesin pencari mini cepat untuk catatanmu.
- **Sepenuhnya offline.** Tidak ada data yang keluar dari mesinmu.

## Kebutuhan

- Python 3.8+ (tanpa paket tambahan)
- [Ollama](https://ollama.com) dengan minimal satu model, untuk jawaban yang dihasilkan (opsional)
- `pypdf` (atau `PyPDF2`) hanya jika ingin mengindeks file PDF

## Mulai cepat

```powershell
# 1. indeks folder dokumen (rekursif)
python rag.py index "C:\Users\tama\Documents\catatan"

# ...dengan embedding untuk pencarian lebih pintar
python rag.py index "C:\Users\tama\Documents\catatan" --embed

# 2. bertanya
python rag.py ask "berapa anggaran proyek?"

# tanpa model LLM - hanya potongan paling relevan
python rag.py ask "resep nasi goreng" --no-llm

# paksa pencarian TF-IDF biasa
python rag.py ask "resep nasi goreng" --no-embed

# lihat isi indeks
python rag.py list
```

Indeks disimpan di `rag_index.json` di samping skrip (atau `--db <path>`).

## Web UI (tanya dari HP)

```powershell
python rag_server.py         # http://IP-PC:8753/
```

Halaman chat untuk bertanya tentang dokumen yang sudah diindeks, dengan daftar sumber
di bawah tiap jawaban. Opsi environment: `RAG_DB` (file indeks), `PORT`, `OLLAMA_URL`.

## Opsi

| Opsi | Arti |
| --- | --- |
| `--db rag_index.json` | lokasi file indeks |
| `--top 5` | jumlah potongan konteks |
| `--model qwen2.5-coder:1.5b` | model Ollama (default: model pertama yang terpasang) |
| `--ollama http://127.0.0.1:11434` | alamat server Ollama |
| `--embed-model <nama>` | model embedding untuk `index --embed` (default: otomatis) |
| `--no-llm` | tanpa model - tampilkan potongan teks |
| `--no-embed` | paksa retrieval TF-IDF |
| `--version` | tampilkan versi |

## Format dokumen yang didukung

- `.md .txt .markdown .rst .log .json .csv` - langsung didukung
- `.pdf` - butuh `pip install pypdf` (atau PyPDF2); tanpa itu PDF dilewati dengan peringatan

## Cara kerja

1. **Ekstraksi** teks tiap file (deteksi encoding otomatis untuk teks, `pypdf` untuk PDF).
2. **Potong** (~900 karakter dengan overlap 150, dipotong di batas kalimat/baris).
3. **Indeks** tiap potongan: hitungan token (TF) plus document frequency (DF) untuk TF-IDF,
   dan opsional satu vektor embedding per potongan.
4. **Cari**: skor cosine TF-IDF dan cosine embedding, dinormalisasi lalu digabung 70/30.
5. **Jawab**: potongan teratas dimasukkan ke prompt model Ollama lokal - atau ditampilkan
   langsung dengan `--no-llm`.

## Tes

```powershell
python -m unittest -v test_rag
```

22 tes mencakup chunking, tokenizing, embedding lokal (determinisme, normalisasi,
kemiripan morfologi), build/load indeks, peringkat pencarian TF-IDF dan hybrid, penyusunan
prompt, dan CLI (`index` / `ask` / `list`, exit code, indeks tidak ada).
Tidak butuh Ollama - semuanya jalan offline.

## Batasan

- Embedding subword menangkap kemiripan bentuk kata, **bukan makna penuh** - "mobil"
  tidak akan cocok dengan "kendaraan". Untuk embedding semantik sejati, gunakan model
  embedding (mis. `nomic-embed-text`) bila build Ollama-mu mendukung embeddings.
- Indeks disimpan sebagai JSON biasa; embedding 512 dimensi membesarkan file
  (~5-10 KB per potongan). Cocok untuk ribuan potongan, bukan jutaan.
- Model LLM kecil bisa menjawab kurang lengkap; kualitas jawaban tergantung model.
- Kualitas ekstraksi PDF tergantung PDF-nya (halaman hasil scan tanpa teks dilewati).

## Rencana

- Indeks inkremental (hanya file yang berubah)
- Pola abaikan per file

## Kontribusi

Issue dan pull request dipersilakan - lihat [CONTRIBUTING.md](CONTRIBUTING.md).

## Lisensi

[MIT](LICENSE) © Reffki Andrea Pratama

English: [README.md](README.md)
