/* RAG web - logika */
(function () {
  'use strict';

  const $ = (sel) => document.querySelector(sel);
  const chat = $('#chat');

  function addBubble(text, cls) {
    const el = document.createElement('div');
    el.className = 'bubble ' + cls;
    el.textContent = text;
    chat.appendChild(el);
    chat.scrollTop = chat.scrollHeight;
    return el;
  }

  async function ask(question) {
    addBubble(question, 'user');
    const thinking = addBubble('mencari di dokumen…', 'thinking');
    try {
      const res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
      });
      const data = await res.json();
      thinking.remove();
      if (!data.ok) {
        addBubble(data.message || 'Gagal', 'error');
        return;
      }
      const bubble = addBubble(data.answer, 'assistant');
      if (data.sources && data.sources.length) {
        const src = document.createElement('span');
        src.className = 'sources';
        src.innerHTML = 'sumber: ' + data.sources.map((s) => `<b>${String(s).replace(/[&<>"]/g, '')}</b>`).join(' · ');
        bubble.appendChild(src);
      }
      if (data.extractive) {
        const badge = document.createElement('span');
        badge.className = 'badge';
        badge.textContent = 'ekstraktif (model tidak tersedia)';
        bubble.appendChild(badge);
      }
      if (data.model) $('#modelText').textContent = data.model;
    } catch (err) {
      thinking.remove();
      addBubble('Koneksi ke server gagal.', 'error');
    }
  }

  $('#askForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = $('#questionInput');
    const q = input.value.trim();
    if (!q) return;
    input.value = '';
    ask(q);
  });

  async function loadDocs() {
    try {
      const data = await fetch('/api/docs').then((r) => r.json());
      const list = $('#docList');
      if (!data.ok) {
        list.innerHTML = `<li class="none">${data.message || 'Indeks belum ada'}</li>`;
        $('#docCount').textContent = '';
        return;
      }
      $('#docCount').textContent = `(${data.files.length} file, ${data.chunks} potongan)`;
      list.innerHTML = data.files.map((f) => `<li>${String(f.path).replace(/[&<>"]/g, '')} (${f.chunks})</li>`).join('')
        || '<li class="none">Tidak ada file.</li>';
      $('#led').className = 'led on';
    } catch (err) {
      $('#docList').innerHTML = '<li class="none">Gagal memuat.</li>';
    }
  }

  async function loadInfo() {
    try {
      const data = await fetch('/api/info').then((r) => r.json());
      $('#modelText').textContent = (data.models && data.models[0]) || 'tanpa model (ekstraktif)';
    } catch (err) { /* diabaikan */ }
  }

  loadInfo();
  loadDocs();
})();
