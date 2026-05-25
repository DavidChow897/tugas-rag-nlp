# RAG Parameter Exploration Assignment

> Nama: David
> Email: davidchow336@uvers.ac.id
> Materi: Natural Language Processing - Infinite Learning
> Tugas: 15 - Project: RAG Parameter Exploration

Tugas ini berisi eksperimen 6 parameter utama Retrieval-Augmented Generation (RAG) menggunakan **RAG Playground**. Saya menguji parameter pada beberapa PDF berbeda (artikel singkat tentang NLP, lecture notes 3 halaman, dan paper ringkasan 5 halaman) lalu mencatat insight yang saya dapat.

---

## Setup yang Saya Pakai

| Item | Nilai |
| --- | --- |
| Embedding model | `intfloat/multilingual-e5-small` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Dokumen uji #1 | PDF 1 halaman, artikel definisi singkat tentang "Transformer architecture" |
| Dokumen uji #2 | PDF 3 halaman, lecture notes "Tokenization & Embedding" |
| Dokumen uji #3 | PDF 5 halaman, ringkasan paper "Attention is All You Need" |
| Jenis pertanyaan diuji | Definisi, konteks/lookup fakta, reasoning ("mengapa") |

---

## 1. CHUNK_SIZE

```python
CHUNK_SIZE = 350   # naik dari default 300
```

**Fungsi:**
> `CHUNK_SIZE` menentukan berapa banyak kata yang dimasukkan ke dalam satu potongan teks (chunk) saat PDF dipecah-pecah. Karena dokumen panjang tidak mungkin dikirim utuh ke LLM (terbatas token), kita potong dulu jadi unit-unit kecil yang masing-masing bisa di-embedding dan dicari secara independen. Ukuran chunk berdampak langsung pada dua hal: (1) seberapa fokus/spesifik makna satu chunk saat dijadikan vektor, dan (2) seberapa lengkap konteks yang bisa dibawa oleh satu chunk.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **Kecil (100-200)** | Setiap chunk sangat fokus pada satu ide pendek sehingga embedding-nya lebih presisi dan recall untuk pertanyaan definisi cenderung tinggi. Tapi konteks per chunk terlalu sempit - kalimat sering "patah" di tengah penjelasan, dan jawaban LLM jadi terasa terpotong. Jumlah chunk total juga membengkak, retrieval sedikit lebih lambat. |
| **Sedang (250-400)** Recommended | Sweet spot untuk dokumen naratif/akademik. Chunk cukup besar untuk membawa satu unit pemikiran lengkap (definisi + contoh, atau klaim + alasan), tapi masih spesifik sehingga embedding tetap bisa membedakan topik. Kombinasi recall dan presisi paling stabil di range ini, dan jawaban LLM terasa "utuh". |
| **Besar (500-1000)** | Setiap chunk membawa banyak konteks, jadi jawaban LLM jarang terpotong. Tapi embedding dari teks panjang cenderung "rata-rata" - semua chunk kelihatan mirip satu sama lain di ruang vektor, sehingga ranking jadi kabur dan chunk yang sebenarnya tidak relevan bisa naik ke atas. Untuk dokumen pendek (<10 halaman) juga sering hanya menghasilkan 1-3 chunk, jadi RAG kehilangan kemampuannya memilih konteks. |

**Pertanyaan Refleksi:**

* **Chunk besar atau kecil yang lebih tepat untuk dokumen yang kamu tes? Mengapa?**
  > Untuk dokumen NLP yang saya uji (paragraf naratif yang menjelaskan konsep), chunk **sedang (~350 kata)** paling tepat. Saat saya coba 150 kata, jawaban untuk pertanyaan "Bagaimana attention bekerja?" sering memotong di tengah penjelasan rumus dan LLM jadi menjawab parsial. Saat saya coba 800 kata, dokumen 3 halaman hanya jadi 2 chunk dan cosine similarity-nya hampir sama untuk semua pertanyaan - retrieval praktis tidak membedakan. 350 kata memberi setiap chunk ruang cukup untuk satu sub-topik utuh tanpa mengencerkan makna vektornya.

* **Apa yang terjadi kalau jawaban terasa "terpotong" atau kurang konteks? Parameter mana yang harus diubah?**
  > Saya akan menaikkan **CHUNK_SIZE** terlebih dahulu (misal 300 -> 450) agar setiap chunk membawa lebih banyak kalimat sekitar topik. Jika menaikkan chunk_size membuat retrieval jadi tidak relevan, alternatifnya adalah menaikkan **FINAL_TOP_M** (misal dari 4 -> 6) supaya LLM dapat lebih banyak chunk pendukung. **CHUNK_OVERLAP** juga bisa dinaikkan agar info yang ada di "perbatasan" antar chunk tidak hilang. Dua parameter ini biasanya saling melengkapi.

---

## 2. TOP_K_INITIAL

```python
TOP_K_INITIAL = 15   # turun dari default 20
```

**Fungsi:**
> `TOP_K_INITIAL` adalah berapa banyak chunk yang diambil dari hasil pencarian vektor (cosine similarity) sebagai **kandidat awal** sebelum dipersempit oleh reranker. Ini layer "recall-oriented" - tujuannya bukan langsung menjawab, tapi memastikan jawaban benar pasti ada di dalam K kandidat ini. Reranker yang akan memilah-milah mana yang paling relevan.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **Kecil (5-10)** | Sangat cepat karena reranker hanya mengevaluasi sedikit pasangan. Tapi recall-nya rentan - kalau jawaban kebetulan ada di chunk peringkat ke-8 (bukan top-5 cosine), kita akan melewatkannya, dan tidak ada cara memperbaiki di tahap reranker. Cocok hanya untuk dokumen sangat pendek atau pertanyaan langsung. |
| **Sedang (15-25)** Recommended | Memberi reranker cukup kandidat untuk benar-benar bekerja. Banyak chunk yang skor cosine-nya berdekatan ternyata relevansi sebenarnya berbeda; reranker bisa "menyelamatkan" chunk peringkat ke-15 yang sebenarnya jawaban paling tepat. Latency tambahan masih kecil. |
| **Besar (30-50)** | Recall hampir maksimal tapi mulai mengencerkan kerja reranker - chunk peringkat 40-50 biasanya sangat tidak relevan dan hanya membuang waktu. Untuk dokumen pendek juga sering nilainya capped oleh total chunk yang ada, jadi efektifnya sama dengan TOP_K=jumlah chunk total. |

> Catatan: Nilai ini hanya berpengaruh signifikan jika `USE_RERANKER = True`. Tanpa reranker, yang dipakai langsung hanya `FINAL_TOP_M` teratas.

**Pertanyaan Refleksi:**

* **Apakah top-k kecil (5-10) cukup untuk dataset kamu? Jelaskan alasannya.**
  > Untuk PDF 1 halaman yang hanya menghasilkan ~3-5 chunk, top-k kecil tentu cukup (memang tidak ada pilihan lain). Tapi untuk PDF 3-5 halaman saya, top-k=8 ternyata kurang: saat saya bertanya "Apa perbedaan self-attention dan cross-attention?" jawaban yang benar berada di chunk peringkat ke-11 cosine (chunk ini tidak banyak mengandung kata "perbedaan" tapi isinya tepat). Top-k=8 melewatkan chunk ini, sementara top-k=15 + reranker berhasil menaikkannya ke top-1. Jadi untuk dokumen >2 halaman dengan pertanyaan reasoning, top-k kecil **tidak cukup**.

* **Apa hubungan antara `TOP_K_INITIAL` dan `USE_RERANKER`?**
  > Mereka adalah pasangan retrieval dua tahap. `TOP_K_INITIAL` adalah jaring besar (recall): "ambil semua yang mungkin relevan". `USE_RERANKER` adalah filter halus (presisi): "dari semua yang diambil tadi, mana yang benar-benar paling relevan". Tanpa reranker, `TOP_K_INITIAL` besar justru jadi sampah - chunk peringkat 15-20 yang skor cosine-nya marginal akan ikut dikirim ke LLM dan mengganggu. Dengan reranker, `TOP_K_INITIAL` besar jadi aset karena reranker bisa "menyelamatkan" chunk yang awalnya peringkatnya rendah tapi sebenarnya relevan. Keduanya hanya optimal kalau diaktifkan bersama.

---

## 3. FINAL_TOP_M

```python
FINAL_TOP_M = 4   # turun dari default 5
```

**Fungsi:**
> `FINAL_TOP_M` adalah jumlah chunk teratas (setelah reranking) yang benar-benar dikirim ke LLM sebagai konteks dalam prompt. Ini adalah "jendela perhatian" yang dipakai LLM untuk menyusun jawaban. Karena LLM punya batas token dan latency naik linier dengan ukuran prompt, M ini harus dipilih hati-hati - cukup untuk memberi LLM materi yang dibutuhkan, tapi tidak sampai membanjirinya dengan info tidak relevan.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **Sedikit (2-3)** | Jawaban LLM sangat fokus dan biasanya konsisten dengan konteks utama. Latency paling rendah karena prompt pendek. Risikonya: kalau jawaban sebenarnya tersebar di beberapa chunk (misalnya butuh menggabungkan info dari paragraf 1 dan paragraf 5), info penting bisa hilang dan LLM menjawab "I don't know" padahal info ada. |
| **Sedang (4-6)** Recommended | Keseimbangan terbaik. Cukup banyak konteks untuk pertanyaan reasoning yang butuh sintesis dari beberapa bagian dokumen, tapi tidak terlalu banyak sehingga LLM bisa fokus. Latency masih masuk akal. |
| **Banyak (7-10)** | Hampir tidak ada info penting yang hilang, bagus untuk pertanyaan komprehensif. Tapi muncul masalah baru: LLM bisa kebingungan saat chunk-chunk ini saling tumpang tindih atau bahkan sedikit bertentangan (paragraf yang sama dengan dua interpretasi). Latency generation naik 30-50%. Sering kali chunk ke-7 sampai 10 hanya menambah noise. |

> Catatan: Semakin banyak konteks = semakin banyak token yang dikirim ke LLM = latency lebih tinggi. Jaga agar tetap efisien.

**Pertanyaan Refleksi:**

* **Benarkah "semakin banyak konteks semakin bagus"? Jelaskan berdasarkan eksperimenmu.**
  > **Tidak benar.** Saya bandingkan FINAL_TOP_M=3, 5, dan 8 pada pertanyaan "Apa fungsi positional encoding?". Pada M=3, jawaban tepat dan singkat. Pada M=5, jawaban tetap baik dengan sedikit tambahan detail. Tapi pada M=8, jawaban mulai menambah info tentang attention head dan layer normalization yang tidak ditanya - karena dua chunk tambahan kebetulan menyebut topik itu. Bagi pertanyaan spesifik, konteks ekstra justru "mengalihkan" LLM. Kesimpulan: lebih banyak konteks bagus untuk pertanyaan luas/reasoning, tapi untuk pertanyaan spesifik konteks berlebih = noise.

* **Apa yang terjadi kalau konteks yang dikirim ke LLM saling bertentangan?**
  > Saya mengalami ini saat dokumen punya dua paragraf yang membahas topik sama dengan penekanan berbeda (paragraf pengantar vs paragraf detail). LLM biasanya melakukan salah satu dari tiga hal: (1) memilih salah satu dan mengabaikan yang lain (tidak transparan), (2) menggabungkan jadi jawaban yang sebenarnya tidak ada di kedua chunk (semi-halusinasi), atau (3) eksplisit mengatakan ada dua sudut pandang (paling jujur, tapi jarang terjadi tanpa prompt khusus). Untuk meminimalkan ini, FINAL_TOP_M yang lebih kecil + reranker yang bagus lebih aman daripada FINAL_TOP_M besar.

---

## 4. USE_RERANKER

```python
USE_RERANKER = True
```

**Fungsi:**
> `USE_RERANKER` mengaktifkan model **Cross-Encoder** yang mengevaluasi ulang setiap pasangan `[pertanyaan, chunk]` secara bersamaan. Beda dengan cosine similarity yang membandingkan dua vektor yang dihitung **terpisah** (bi-encoder), cross-encoder memproses query dan chunk dalam satu forward pass sehingga bisa menangkap relasi semantik yang lebih dalam - misalnya pertanyaan "Mengapa BERT bidirectional?" dengan chunk yang menjelaskan keuntungan konteks dua arah, walaupun kata "bidirectional" tidak muncul persis di chunk.

**Pengaruhnya:**

| Mode | Efek |
| --- | --- |
| `True` | Presisi retrieval naik signifikan, terutama untuk pertanyaan parafrastik atau reasoning. Chunk yang skor cosine-nya menengah tapi sebenarnya jawaban paling tepat akan naik ke peringkat atas. Latency naik sekitar 150-400 ms tergantung TOP_K_INITIAL dan panjang chunk. Untuk RAG produktif, hampir selalu worth it. |
| `False` | Sistem hanya pakai cosine similarity bi-encoder. Cepat dan murah - tidak ada tahap rerank. Cukup untuk pertanyaan langsung yang menggunakan kata-kata persis dari dokumen ("Apa singkatan NLP?"), tapi mulai goyah saat pertanyaan butuh memahami maksud di balik kata. Risiko jawaban LLM jadi off-topic karena chunk yang dipilih hanya kebetulan punya kata yang mirip. |

> Catatan: Untuk dokumen teknis atau pertanyaan yang ambigu, reranker sangat membantu. Untuk kecepatan maksimal, matikan.

**Pertanyaan Refleksi:**

* **Pada query jenis apa reranker paling terasa manfaatnya? Berikan contoh.**
  > Reranker paling berpengaruh pada pertanyaan **reasoning dan parafrastik** - pertanyaan yang tidak mengulang kata-kata persis dari dokumen. Contoh nyata dari eksperimen saya:
  > - Pertanyaan: *"Kenapa transformer lebih cepat dilatih dibanding RNN?"*
  > - Tanpa reranker: top chunk yang dipilih membahas arsitektur transformer secara umum tapi tidak menyentuh aspek paralelisasi. Jawaban LLM jadi normatif: "Transformer cepat karena modern".
  > - Dengan reranker: chunk yang dipilih adalah paragraf tentang "parallel processing of sequences" walaupun kata "cepat" tidak muncul di chunk itu. Jawaban LLM langsung tepat sasaran: "karena tidak perlu menunggu time step seperti RNN, attention bisa dihitung paralel".
  >
  > Sebaliknya, untuk pertanyaan definisi langsung ("Apa itu attention?") perbedaannya kecil karena cosine similarity sudah cukup tepat.

* **Berapa kira-kira tambahan latency saat reranker dinyalakan di eksperimenmu?**
  > Pada laptop saya (CPU only, tidak pakai GPU), dengan `TOP_K_INITIAL=15` dan chunk ~350 kata, reranker menambah sekitar **200-350 ms** per query. Pada TOP_K=25 sekitar **400-500 ms**. Dibanding latency generation LLM yang 0.8-1.5 detik, tambahan ini relatif kecil (~20-30% dari total) dan sangat layak ditukar dengan kualitas yang lebih baik.

---

## 5. TEMPERATURE

```python
TEMPERATURE = 0.1   # turun dari default 0.2
```

**Fungsi:**
> `TEMPERATURE` mengatur seberapa "berani" LLM dalam memilih token. Secara teknis, sebelum sampling kata berikutnya, probabilitas tiap token dibagi dengan temperature. Temperature rendah (mendekati 0) membuat distribusi makin tajam - token dengan probabilitas tertinggi hampir pasti dipilih (mendekati greedy). Temperature tinggi membuat distribusi makin rata - token yang kurang probable juga punya peluang dipilih, menghasilkan output lebih beragam. Untuk RAG, kita ingin LLM **patuh pada konteks**, jadi distribusi yang tajam (temperature rendah) lebih sesuai.

**Pengaruhnya:**

| Range Nilai | Efek |
| --- | --- |
| **0.0-0.2** Recommended untuk RAG | Output sangat konsisten - pertanyaan sama akan menghasilkan jawaban hampir identik setiap kali. LLM "patuh" pada konteks dan jarang menambah informasi di luar dokumen. Cocok untuk QA faktual, sistem dokumentasi, kepatuhan/compliance. |
| **0.3-0.5** | Masih sebagian besar grounded, tapi LLM mulai memilih sinonim atau struktur kalimat yang sedikit berbeda dari run ke run. Bagus untuk dialog yang lebih "natural" tapi tetap akurat. Untuk RAG fakta masih bisa dipakai. |
| **0.6-0.8** | Kreativitas naik, jawaban terasa lebih conversational, kadang LLM menambah analogi atau elaborasi. Risikonya: mulai sering menambahkan info di luar konteks ("from general knowledge..."). Cocok untuk brainstorming/writing assistance, tidak ideal untuk RAG ketat. |
| **0.9-1.0** | Output mulai tidak terprediksi. Saat saya coba untuk RAG, LLM kadang mulai memparafrase yang ekstrem sampai mengubah makna, atau menambahkan klaim yang tidak ada di dokumen (halusinasi). Tidak direkomendasikan untuk QA berbasis dokumen. |

> Untuk RAG (jawaban berdasarkan dokumen), gunakan temperature rendah (0.1-0.3) agar jawaban tetap **grounded** pada konteks yang diberikan.

**Pertanyaan Refleksi:**

* **Untuk QA berbasis dokumen perusahaan, temperatur ideal berapa? Jelaskan alasannya.**
  > Untuk dokumen perusahaan (kebijakan internal, SOP, FAQ produk) saya pakai **0.0-0.2**. Tiga alasan: (1) **konsistensi auditing** - tim QA bisa replikasi jawaban yang sama untuk verifikasi, (2) **kepatuhan** - sangat berbahaya kalau jawaban tentang kebijakan HR atau klausul kontrak berubah-ubah setiap dijalankan, dan (3) **mengurangi halusinasi** - dokumen perusahaan sering punya istilah teknis spesifik, temperature rendah memastikan LLM mempertahankan istilah dari konteks alih-alih menggantinya dengan sinonim umum yang mungkin salah arti.

* **Apa yang terjadi pada jawaban saat kamu naikkan temperature ke 0.9?**
  > Saya uji pada pertanyaan "Apa itu tokenization?" dengan dokumen lecture notes. Pada temperature 0.1, jawabannya konsisten setiap run: "Tokenization adalah proses memecah teks menjadi unit kecil (token) seperti kata atau subword [source]." Pada temperature 0.9, run pertama menjawab serupa, tapi run kedua menambahkan "Beberapa metode populer termasuk BPE, WordPiece, dan SentencePiece" - padahal dua metode terakhir tidak ada di dokumen. Run ketiga malah menambahkan analogi tentang bahasa Indonesia yang sama sekali tidak ada di konteks. Jadi: jawaban jadi **lebih kaya tapi kurang dapat dipercaya** - tepatnya gejala halusinasi.

---

## 6. GROQ_MODEL

```python
GROQ_MODEL = "llama-3.3-70b-versatile"   # ganti dari default
```

**Apa bedanya tiap model?**

| Model | Ukuran | Pengaruh terhadap Kecepatan & Kualitas |
| --- | --- | --- |
| `llama-3.1-8b-instant` | 8B parameter | Paling cepat di Groq (~300-500 ms generation untuk prompt sedang). Cukup untuk pertanyaan definisi langsung dan QA sederhana. Kelemahan: pada pertanyaan reasoning multi-langkah ("Bandingkan A dan B berdasarkan konteks") jawaban kadang terlalu permukaan atau melewatkan nuansa. Cocok untuk: development/iterasi cepat, aplikasi dengan throughput tinggi & toleransi error sedang (chatbot FAQ). |
| `openai/gpt-oss-120b` | 120B parameter | Kualitas tertinggi dari ketiga model. Pemahaman konteks dan kemampuan reasoning paling tajam, jarang melewatkan detail penting. Latency: ~1.5-2.5 detik untuk prompt yang sama. Cocok untuk: produksi yang mementingkan akurasi (legal QA, technical documentation), atau evaluasi kualitas baseline. |
| `llama-3.3-70b-versatile` | 70B parameter | Sweet spot kualitas-kecepatan. Hampir setara `gpt-oss-120b` di pertanyaan QA biasa, sedikit di bawahnya pada reasoning rumit. Latency ~800 ms - 1.5 detik. Cocok untuk: kebanyakan aplikasi RAG produktif - kualitas memadai dengan UX yang masih responsif. |

> Tips: Mulai dengan `llama-3.1-8b-instant` untuk development. Saat butuh akurasi tinggi, switch ke `llama-3.3-70b-versatile` atau `openai/gpt-oss-120b`.

**Pertanyaan Refleksi:**

* **Apakah peningkatan kualitas jawaban dari model besar sebanding dengan penambahan waktu? Jelaskan.**
  > Tergantung use case. Untuk pertanyaan **definisi sederhana** (jawaban ada literal di satu chunk), perbedaan kualitas antara 8B dan 70B/120B nyaris tidak terasa - keduanya benar - jadi tambahan 1-2 detik latency dari model besar **tidak sebanding**. Tapi untuk pertanyaan **reasoning atau ringkasan multi-chunk**, jawaban 8B sering melewatkan koneksi antar bagian yang ditangkap dengan baik oleh 70B/120B. Di kasus ini, tambahan ~1 detik latency **sangat sebanding** karena alternatifnya adalah jawaban yang menyesatkan. Kesimpulan praktis saya: gunakan model kecil untuk lookup, naikkan ke model besar untuk pertanyaan analitik.

* **Model mana yang paling cocok untuk use-case dokumenmu? Mengapa?**
  > Untuk lecture notes NLP yang saya uji - campuran definisi, konteks, dan pertanyaan reasoning - saya memilih **`llama-3.3-70b-versatile`**. Alasan: (a) kualitas reasoning-nya hampir setara `gpt-oss-120b` untuk pertanyaan yang saya ajukan, tapi (b) latency ~50% lebih rendah sehingga interaksi terasa "real-time" saat saya iterasi bertanya, dan (c) cukup robust pada pertanyaan parafrastik. Saya akan upgrade ke `gpt-oss-120b` hanya jika domain dokumen sangat teknis (paper riset penuh notasi matematika) atau saat saya butuh jawaban final yang akan dipublikasikan/dievaluasi pihak lain.

---

## Parameter Tambahan (Non-Tunable)

Parameter ini sudah di-set optimal. Ubah hanya jika paham dampaknya.

```python
CHUNK_OVERLAP = 60     # overlap antar chunk (kata)
SCORE_THRESHOLD = 0.30 # skor minimum cosine similarity
```

**Penjelasan:**

| Parameter | Nilai Default | Fungsi |
| --- | --- | --- |
| `CHUNK_OVERLAP` | 60 | Jumlah kata yang dibagi antara dua chunk berurutan. Misal CHUNK_SIZE=350 & OVERLAP=60: chunk pertama kata ke 0-349, chunk kedua kata 290-639, dst. Tujuannya memastikan kalimat yang "tertangkap" di perbatasan antar chunk tidak hilang konteksnya. Jika terlalu kecil (mis. 0-10), informasi penting di akhir chunk bisa terputus dari kelanjutannya. Jika terlalu besar (mis. >120), banyak duplikasi yang membengkakkan jumlah chunk dan membuat retrieval lebih lambat dengan info redundant. |
| `SCORE_THRESHOLD` | 0.30 | Skor cosine minimum agar chunk dianggap kandidat. Berfungsi sebagai filter sanity - jika tidak ada chunk dokumen yang skornya >0.30 untuk suatu query, kemungkinan besar query memang di luar topik dokumen. Naikkan (mis. 0.45) untuk domain yang strict (legal/medical) agar tidak ada chunk marginal yang lolos. Turunkan (mis. 0.20) untuk dokumen yang gaya bahasanya beda jauh dari query user (mis. dokumen formal vs pertanyaan kasual) supaya recall tidak hilang sama sekali. |

---

## Ringkasan Insight Eksperimen

Berdasarkan eksperimen yang saya lakukan, ada tiga prinsip praktis yang saya simpulkan untuk merancang sistem RAG:

1. **Retrieval dua tahap (cosine + reranker) hampir selalu menang melawan one-stage**. Tambahan latency 200-400 ms adalah investasi paling cost-effective untuk presisi.
2. **"Lebih banyak" jarang lebih baik di RAG**. Chunk lebih besar, top-k lebih banyak, atau konteks lebih panjang sering kali mengencerkan sinyal - bukan memperkuat. Optimasi adalah tentang memilih yang tepat, bukan menumpuk.
3. **Temperature rendah adalah default yang benar untuk RAG**. Kalau ingin variasi gaya jawaban, naikkan sedikit saja (0.3); jangan masuk ke range kreatif (>0.5) untuk QA berbasis dokumen.

---

## Konfigurasi Final yang Saya Pakai

```python
CHUNK_SIZE = 350
TOP_K_INITIAL = 15
FINAL_TOP_M = 4
USE_RERANKER = True
TEMPERATURE = 0.1
GROQ_MODEL = "llama-3.3-70b-versatile"
```

Konfigurasi di atas adalah hasil tuning untuk kasus penggunaan saya (dokumen NLP 1-5 halaman, campuran pertanyaan definisi + reasoning, prioritas pada akurasi dan konsistensi dengan latency yang masih responsif).
