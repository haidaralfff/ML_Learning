# LAPORAN PRAKTIKUM 1 — DECISION TREE (ID3 / C4.5 SEDERHANA)

**File Notebook:** `notebook/desiciontree.ipynb`

---

## SOAL TUGAS PRAKTIKUM 1

1. Tambahkan langkah pengujian dan hitung RMSE serta akurasinya.
2. Cobalah menggunakan data lain dengan jumlah yang lebih banyak (min. 100).
3. Lakukan perhitungan manual menggunakan data yang sama. Coba jalankan program menggunakan 20 data yang Anda miliki, dan analisis hasilnya dengan perhitungan yang Anda lakukan.

---

## LANDASAN TEORI DAN RUMUS PERHITUNGAN

Seluruh implementasi kode pada program (dibangun dari awal / *from scratch*) dan perhitungan manual mengacu pada rumus berikut:

**1. Entropy — Ukuran Ketidakmurnian Himpunan Data (S)**

> **H(S) = - Σ (pᵢ × log₂(pᵢ))**  
> dengan **pᵢ = nᵢ / |S|**

Keterangan:
- **nᵢ** = jumlah sampel pada kelas ke-i
- **|S|** = total seluruh sampel pada himpunan data S
- Nilai **H(S) = 0** jika seluruh anggota himpunan berasal dari satu kelas yang sama (murni), dan **H(S) = 1** jika proporsi dua kelas terbagi rata 50% : 50%.

**2. Information Gain — Penurunan Entropy Berdasarkan Fitur (A)**

> **Gain(S, A) = H(S) - Σ [ (|Sᵥ| / |S|) × H(Sᵥ) ]**

Keterangan:
- **Sᵥ** = subset data dari S yang memiliki nilai fitur A = v
- **|Sᵥ|** = jumlah sampel pada subset Sᵥ
- Fitur dengan nilai **Gain(S, A) terbesar** dipilih sebagai simpul pemecah cabang (*Root Node / Splitting Node*).

**3. Akurasi (Accuracy)**

> **Akurasi = (Jumlah Prediksi Benar / Total Data Uji) × 100%**

**4. RMSE (Root Mean Squared Error)**

> **RMSE = √ [ (1 / n) × Σ (yᵢ - ŷᵢ)² ]**

Keterangan:
- **yᵢ** = label aktual data ke-i (0 atau 1)
- **ŷᵢ** = label hasil prediksi model untuk data ke-i (0 atau 1)
- **n** = jumlah data uji
- Pada klasifikasi biner {0, 1}, nilai (yᵢ - ŷᵢ)² bernilai 1 jika salah prediksi dan 0 jika benar, sehingga **RMSE = √(Jumlah Salah / n) = √(1 - Akurasi)**.

---

## 1. LANGKAH PENGUJIAN SERTA PERHITUNGAN AKURASI DAN RMSE (SOAL 1)

### 1.1 Langkah-Langkah Pengujian
Prosedur pengujian yang ditambahkan pada program adalah sebagai berikut:
1. **Pengacakan Data (Random Shuffling):** Mengacak urutan indeks seluruh data (10.000 baris) menggunakan `random.seed(42)` agar sebaran kelas merata dan hasil pengujian selalu konsisten saat dijalankan ulang.
2. **Pembagian Data Latih dan Data Uji (Split 80 : 20):**
   - **Data Latih (`x_latih`, `y_latih`):** 8.000 baris data (80%) digunakan khusus untuk membentuk struktur pohon keputusan melalui fungsi `buat_tree()`.
   - **Data Uji (`x_uji`, `y_uji`):** 2.000 baris data (20%) dipisahkan sebagai data uji (*unseen data*) untuk mengevaluasi performa model.
3. **Proses Prediksi (`prediksi()`):** Setiap baris pada data uji ditelusuri mulai dari simpul akar (*root node*) mengikuti cabang nilai fiturnya hingga mencapai simpul daun (*leaf node* bernilai 0 atau 1). Jika ada kombinasi nilai fitur yang belum pernah muncul pada cabang data latih, prediksi diambil dari kelas daun terbanyak pada cabang tersebut (`semua_daun()`).
4. **Perhitungan Akurasi dan RMSE (`akurasi()` dan `rmse()`):** Membandingkan label asli data uji (`y_uji`) dengan label hasil prediksi (`y_pred`).

### 1.2 Kode Program Pengujian pada Notebook
```python
# Langkah pengujian: split data latih/uji 80/20, hitung akurasi dan RMSE
import random
random.seed(42)
idx = list(range(len(x)))
random.shuffle(idx)
batas = int(0.8 * len(x))
train_idx, test_idx = idx[:batas], idx[batas:]

x_latih = [x[i] for i in train_idx]
y_latih = [y[i] for i in train_idx]
x_uji = [x[i] for i in test_idx]
y_uji = [y[i] for i in test_idx]

# Bangun pohon dari data latih
tree_besar = buat_tree(x_latih, y_latih, list(range(len(x_latih[0]))))

# Prediksi data uji
y_pred = [prediksi(tree_besar, xi) for xi in x_uji]

# Hitung akurasi dan RMSE pada data uji
acc = akurasi(y_uji, y_pred)
err = rmse(y_uji, y_pred)

print("data latih:", len(x_latih), "| data uji:", len(x_uji))
print("akurasi data uji: %.4f (%.2f%%)" % (acc, acc * 100))
print("RMSE data uji: %.4f" % err)
```

### 1.3 Hasil Pengujian pada Data Uji (2.000 Sampel)

| Parameter / Metrik Evaluasi | Nilai Hasil | Perhitungan / Keterangan |
| :--- | :--- | :--- |
| Total Sampel Dataset | 10.000 baris | Dataset bersih tanpa nilai kosong |
| Jumlah Data Latih (80%) | 8.000 baris | Digunakan untuk membangun pohon (`tree_besar`) |
| Jumlah Data Uji (20%) | 2.000 baris | Digunakan untuk menguji prediksi model |
| Jumlah Prediksi Benar | 1.641 sampel | 1.637 True Positive + 4 True Negative |
| Jumlah Prediksi Salah | 359 sampel | 347 False Positive + 12 False Negative |
| **Akurasi Data Uji** | **0,8205 (82,05%)** | (1.641 / 2.000) × 100% = 82,05% |
| **RMSE Data Uji** | **0,4237** | √(359 / 2.000) = √0,1795 = 0,4237 |
| Baseline Akurasi Mayoritas | 81,19% | Akurasi jika menebak semua data bernilai Puas (1) |

### 1.4 Tabel Confusion Matrix pada Data Uji (2.000 Sampel)

| Kelas Aktual \ Prediksi | Prediksi Tidak Puas (0) | Prediksi Puas (1) | Total Aktual |
| :--- | :--- | :--- | :--- |
| **Aktual Tidak Puas (0)** | **4** (True Negative) | **347** (False Positive) | 351 sampel |
| **Aktual Puas (1)** | **12** (False Negative) | **1.637** (True Positive) | 1.649 sampel |
| **Total Prediksi** | 16 sampel | 1.984 sampel | **2.000 sampel** |

**Analisis Hasil Pengujian Soal 1:**
Model menghasilkan akurasi pengujian sebesar **82,05%** dan RMSE sebesar **0,4237**. Berdasarkan *Confusion Matrix*, tingginya akurasi ini dipengaruhi oleh ketimpangan jumlah kelas (*class imbalance*), di mana mayoritas pelanggan berada pada kelas Puas (81,19%). Dari 351 pelanggan yang sebenarnya Tidak Puas (0) pada data uji, model pohon penuh (*unpruned* 352 daun) hanya mendeteksi 4 pelanggan dengan benar (Recall kelas 0 = 1,14%), sedangkan 347 lainnya ikut ditebak sebagai kelas mayoritas Puas (1).

---

## 2. PENGGUNAAN DATA LAIN DENGAN JUMLAH LEBIH BANYAK — MIN. 100 DATA (SOAL 2)

### 2.1 Deskripsi Dataset yang Digunakan
Untuk memenuhi Soal 2 (menggunakan dataset lain dengan jumlah minimal 100 baris), digunakan dataset layanan pelanggan e-commerce dari Kaggle API (`kagglehub`):

- **Sumber Dataset:** *eCommerce Customer Service Satisfaction* (`ddosad/ecommerce-customer-service-satisfaction`), file `Customer_support_data.csv`.
- **Jumlah Data yang Digunakan:** **10.000 baris data** (100 kali lipat lebih banyak dari batas minimum 100 data).
- **Fitur Input (4 Fitur Kategorikal):** `channel_name`, `category`, `Tenure Bucket`, dan `Agent Shift`.
- **Target Output (`Puas`):** Diambil dari kolom `CSAT Score` (skala 1–5), dengan aturan biner:
  - **Puas (`1`):** jika `CSAT Score >= 4`
  - **Tidak Puas (`0`):** jika `CSAT Score < 4`
- **Distribusi Target pada 10.000 Data:**
  - **Puas (`1`):** 8.119 sampel (81,19%)
  - **Tidak Puas (`0`):** 1.881 sampel (18,81%)

### 2.2 Tabel Kamus Encoding Fitur Kategorikal
Seluruh nilai teks kategorikal pada ke-4 fitur diurutkan sesuai abjad dan diubah menjadi kode angka integer sebagai berikut:

| Indeks Fitur | Nama Fitur | Pemetaan Nilai Kategori ke Angka (`kamus`) |
| :--- | :--- | :--- |
| **Fitur 0** | `channel_name` | Email = 1, Inbound = 2, Outcall = 3 |
| **Fitur 1** | `category` | App/website = 1, Cancellation = 2, Feedback = 3, Offers & Cashback = 4, Onboarding related = 5, Order Related = 6, Others = 7, Payments related = 8, Product Queries = 9, Refund Related = 10, Returns = 11, Shopzilla Related = 12 |
| **Fitur 2** | `Tenure Bucket` | 0-30 = 1, 31-60 = 2, 61-90 = 3, >90 = 4, On Job Training = 5 |
| **Fitur 3** | `Agent Shift` | Afternoon = 1, Evening = 2, Morning = 3, Night = 4, Split = 5 |

### 2.3 Peringkat Information Gain pada Data Latih (8.000 Sampel)
Hasil perhitungan *Information Gain* masing-masing fitur pada data latih adalah:
1. **`category` (Fitur 1):** Gain = **0,0089 bits** (Terpilih menjadi *Root Node*)
2. **`Tenure Bucket` (Fitur 2):** Gain = **0,0055 bits**
3. **`Agent Shift` (Fitur 3):** Gain = **0,0029 bits**
4. **`channel_name` (Fitur 0):** Gain = **0,0011 bits**

---

## 3. PERHITUNGAN MANUAL 20 DATA, EKSEKUSI PROGRAM, DAN ANALISIS HASIL (SOAL 3)

Pada Soal 3, dilakukan perhitungan manual menggunakan **20 baris data pertama (`x[:20]`, `y[:20]`)** dari dataset yang sama, kemudian dijalankan pada program di notebook untuk dianalisis kesesuaiannya.

### 3.1 Tabel 20 Data Pertama (`x20` dan `y20`)

| No | channel_name (Fitur 0) | category (Fitur 1) | Tenure Bucket (Fitur 2) | Agent Shift (Fitur 3) | Kode Input [x0, x1, x2, x3] | Target Puas (y) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Outcall (3) | Product Queries (9) | On Job Training (5) | Morning (3) | [3, 9, 5, 3] | **1** |
| 2 | Outcall (3) | Product Queries (9) | >90 (4) | Morning (3) | [3, 9, 4, 3] | **1** |
| 3 | Inbound (2) | Order Related (6) | On Job Training (5) | Evening (2) | [2, 6, 5, 2] | **1** |
| 4 | Inbound (2) | Returns (11) | >90 (4) | Evening (2) | [2, 11, 4, 2] | **1** |
| 5 | Inbound (2) | Cancellation (2) | 0-30 (1) | Morning (3) | [2, 2, 1, 3] | **1** |
| 6 | Email (1) | Returns (11) | 0-30 (1) | Morning (3) | [1, 11, 1, 3] | **1** |
| 7 | Outcall (3) | Product Queries (9) | >90 (4) | Morning (3) | [3, 9, 4, 3] | **1** |
| 8 | Inbound (2) | Returns (11) | On Job Training (5) | Evening (2) | [2, 11, 5, 2] | **1** |
| 9 | Inbound (2) | Returns (11) | >90 (4) | Split (5) | [2, 11, 4, 5] | **1** |
| 10 | Inbound (2) | Shopzilla Related (12) | 31-60 (2) | Evening (2) | [2, 12, 2, 2] | **1** |
| 11 | Outcall (3) | Returns (11) | 0-30 (1) | Evening (2) | [3, 11, 1, 2] | **1** |
| 12 | Inbound (2) | Order Related (6) | >90 (4) | Split (5) | [2, 6, 4, 5] | **0** |
| 13 | Inbound (2) | Shopzilla Related (12) | On Job Training (5) | Morning (3) | [2, 12, 5, 3] | **1** |
| 14 | Inbound (2) | Shopzilla Related (12) | >90 (4) | Morning (3) | [2, 12, 4, 3] | **1** |
| 15 | Inbound (2) | Returns (11) | 0-30 (1) | Morning (3) | [2, 11, 1, 3] | **1** |
| 16 | Inbound (2) | Returns (11) | >90 (4) | Afternoon (1) | [2, 11, 4, 1] | **1** |
| 17 | Inbound (2) | Returns (11) | 0-30 (1) | Morning (3) | [2, 11, 1, 3] | **1** |
| 18 | Inbound (2) | Order Related (6) | On Job Training (5) | Morning (3) | [2, 6, 5, 3] | **0** |
| 19 | Inbound (2) | Cancellation (2) | 31-60 (2) | Evening (2) | [2, 2, 2, 2] | **1** |
| 20 | Inbound (2) | Order Related (6) | 31-60 (2) | Evening (2) | [2, 6, 2, 2] | **1** |

**Ringkasan Jumlah Kelas pada 20 Data:**
- Total Data (N) = **20 sampel**
- Jumlah Puas (1) = **18 sampel** (p₁ = 18/20 = 0,90)
- Jumlah Tidak Puas (0) = **2 sampel** (p₀ = 2/20 = 0,10, yaitu data **#12** dan **#18**)

---

### 3.2 Perhitungan Manual Langkah demi Langkah

#### Langkah 1: Menghitung Entropy Awal H(S)
- H(S) = - (18/20) × log₂(18/20) - (2/20) × log₂(2/20)
- H(S) = - (0,90 × -0,152003) - (0,10 × -3,321928)
- H(S) = 0,136803 + 0,332193 = **0,4690**

---

#### Langkah 2: Menghitung Information Gain Tiap Fitur pada Simpul Akar (Level 1)

**A. Fitur 0: `channel_name`**

| Nilai Fitur | Nomor Data | Jumlah (\|Sᵥ\|) | Puas (1) | Tidak Puas (0) | Perhitungan Entropy Subset H(Sᵥ) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Email (1) | #6 | 1 | 1 | 0 | 0,0000 (murni kelas 1) |
| Inbound (2) | #3, #4, #5, #8, #9, #10, #12, #13, #14, #15, #16, #17, #18, #19, #20 | 15 | 13 | 2 | -(13/15)log₂(13/15) - (2/15)log₂(2/15) = **0,5665** |
| Outcall (3) | #1, #2, #7, #11 | 4 | 4 | 0 | 0,0000 (murni kelas 1) |

- Entropy Tertimbang = (1/20 × 0) + (15/20 × 0,5665) + (4/20 × 0) = **0,4249**
- **Gain(S, channel_name)** = 0,4690 - 0,4249 = **0,0441**

**B. Fitur 1: `category`**

| Nilai Fitur | Nomor Data | Jumlah (\|Sᵥ\|) | Puas (1) | Tidak Puas (0) | Perhitungan Entropy Subset H(Sᵥ) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Cancellation (2) | #5, #19 | 2 | 2 | 0 | 0,0000 (murni kelas 1) |
| Order Related (6) | #3, #12, #18, #20 | 4 | 2 | 2 | -(2/4)log₂(2/4) - (2/4)log₂(2/4) = **1,0000** |
| Product Queries (9) | #1, #2, #7 | 3 | 3 | 0 | 0,0000 (murni kelas 1) |
| Returns (11) | #4, #6, #8, #9, #11, #15, #16, #17 | 8 | 8 | 0 | 0,0000 (murni kelas 1) |
| Shopzilla Related (12) | #10, #13, #14 | 3 | 3 | 0 | 0,0000 (murni kelas 1) |

- Entropy Tertimbang = (2/20 × 0) + (4/20 × 1,0000) + (3/20 × 0) + (8/20 × 0) + (3/20 × 0) = **0,2000**
- **Gain(S, category)** = 0,4690 - 0,2000 = **0,2690 (Gain Tertinggi → Terpilih sebagai Akar Pohon)**

**C. Fitur 2: `Tenure Bucket`**

| Nilai Fitur | Nomor Data | Jumlah (\|Sᵥ\|) | Puas (1) | Tidak Puas (0) | Perhitungan Entropy Subset H(Sᵥ) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 0-30 (1) | #5, #6, #11, #15, #17 | 5 | 5 | 0 | 0,0000 (murni kelas 1) |
| 31-60 (2) | #10, #19, #20 | 3 | 3 | 0 | 0,0000 (murni kelas 1) |
| >90 (4) | #2, #4, #7, #9, #12, #14, #16 | 7 | 6 | 1 | -(6/7)log₂(6/7) - (1/7)log₂(1/7) = **0,5917** |
| On Job Training (5) | #1, #3, #8, #13, #18 | 5 | 4 | 1 | -(4/5)log₂(4/5) - (1/5)log₂(1/5) = **0,7219** |

- Entropy Tertimbang = (5/20 × 0) + (3/20 × 0) + (7/20 × 0,5917) + (5/20 × 0,7219) = 0,2071 + 0,1805 = **0,3876**
- **Gain(S, Tenure Bucket)** = 0,4690 - 0,3876 = **0,0814**

**D. Fitur 3: `Agent Shift`**

| Nilai Fitur | Nomor Data | Jumlah (\|Sᵥ\|) | Puas (1) | Tidak Puas (0) | Perhitungan Entropy Subset H(Sᵥ) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Afternoon (1) | #16 | 1 | 1 | 0 | 0,0000 (murni kelas 1) |
| Evening (2) | #3, #4, #8, #10, #11, #19, #20 | 7 | 7 | 0 | 0,0000 (murni kelas 1) |
| Morning (3) | #1, #2, #5, #6, #7, #13, #14, #15, #17, #18 | 10 | 9 | 1 | -(9/10)log₂(9/10) - (1/10)log₂(1/10) = **0,4690** |
| Split (5) | #9, #12 | 2 | 1 | 1 | -(1/2)log₂(1/2) - (1/2)log₂(1/2) = **1,0000** |

- Entropy Tertimbang = (1/20 × 0) + (7/20 × 0) + (10/20 × 0,4690) + (2/20 × 1,0000) = 0,2345 + 0,1000 = **0,3345**
- **Gain(S, Agent Shift)** = 0,4690 - 0,3345 = **0,1345**

---

#### Langkah 3: Pemecahan Cabang Level 2 pada `category = Order Related (6)`
Setelah simpul akar dipecah oleh `category` (Fitur 1):
- Nilai `Cancellation (2)`, `Product Queries (9)`, `Returns (11)`, dan `Shopzilla Related (12)` sudah memiliki Entropy = 0, sehingga langsung menjadi **Daun = 1 (Puas)**.
- Nilai `Order Related (6)` masih memiliki 4 data (#3, #12, #18, #20) dengan 2 Puas dan 2 Tidak Puas (**Entropy awal subset = 1,0000**). Dilakukan perhitungan Gain untuk 3 fitur tersisa pada subset ini:
  1. **Fitur `channel_name` (0):** Keempat data bernilai `Inbound (2)` → Entropy = 1,0000 → **Gain = 0,0000**.
  2. **Fitur `Tenure Bucket` (2):**
     - `31-60 (2)` (#20 → label 1): 1 data (H = 0)
     - `>90 (4)` (#12 → label 0): 1 data (H = 0)
     - `On Job Training (5)` (#3 → label 1, #18 → label 0): 2 data (H = 1,0000)
     - **Gain(Order Related, Tenure Bucket)** = 1,0000 - (2/4 × 1,0000) = **0,5000**.
  3. **Fitur `Agent Shift` (3):**
     - `Evening (2)` (#3 → label 1, #20 → label 1): 2 data, semuanya Puas (1) → **H = 0**
     - `Morning (3)` (#18 → label 0): 1 data, Tidak Puas (0) → **H = 0**
     - `Split (5)` (#12 → label 0): 1 data, Tidak Puas (0) → **H = 0**
     - **Gain(Order Related, Agent Shift)** = 1,0000 - 0 = **1,0000 (Gain Tertinggi → Terpilih sebagai Cabang Level 2)**.

#### Struktur Pohon Keputusan Hasil Perhitungan Manual (20 Data)
- **Simpul Akar: Fitur 1 (`category`)**
  - Jika `category = 2 (Cancellation)` → **Daun: 1 (Puas)**
  - Jika `category = 6 (Order Related)` → **Cek Fitur 3 (`Agent Shift`)**:
    - Jika `Agent Shift = 2 (Evening)` → **Daun: 1 (Puas)**
    - Jika `Agent Shift = 3 (Morning)` → **Daun: 0 (Tidak Puas)**
    - Jika `Agent Shift = 5 (Split)` → **Daun: 0 (Tidak Puas)**
  - Jika `category = 9 (Product Queries)` → **Daun: 1 (Puas)**
  - Jika `category = 11 (Returns)` → **Daun: 1 (Puas)**
  - Jika `category = 12 (Shopzilla Related)` → **Daun: 1 (Puas)**

---

### 3.3 Hasil Eksekusi Program Menggunakan 20 Data pada Notebook

Berikut adalah kode dan hasil output saat program dijalankan dengan 20 data pertama pada notebook:

```python
# Soal 3: eksperimen perhitungan manual dengan 20 data pertama
x20 = x[:20]
y20 = y[:20]

print("jumlah puas(1):", y20.count(1), "| tidak puas(0):", y20.count(0))
print("entropy awal:", round(entropy(y20), 4))

for i, nama in enumerate(fitur):
    print("gain", nama, ":", round(gain(x20, y20, i), 4))

tree20 = buat_tree(x20, y20, list(range(len(x20[0]))))
print("decision tree 20 data:", tree20)

y_pred20 = [prediksi(tree20, xi) for xi in x20]
acc20 = akurasi(y20, y_pred20)
err20 = rmse(y20, y_pred20)
print("akurasi 20 data: %.4f (%.2f%%)" % (acc20, acc20 * 100))
print("RMSE 20 data: %.4f" % err20)
```

**Output Program:**
```text
jumlah puas(1): 18 | tidak puas(0): 2
entropy awal: 0.469

gain channel_name : 0.0441
gain category : 0.269
gain Tenure Bucket : 0.0814
gain Agent Shift : 0.1345

decision tree 20 data: {1: {2: 1, 6: {3: {2: 1, 3: 0, 5: 0}}, 9: 1, 11: 1, 12: 1}}

prediksi: [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1]
akurasi 20 data: 1.0000 (100.00%)
RMSE 20 data: 0.0000
```

---

### 3.4 Analisis Perbandingan Hasil Perhitungan Manual vs Program

#### 1. Tabel Perbandingan Perhitungan Manual dan Eksekusi Program (20 Data)

| Komponen Evaluasi | Hasil Perhitungan Manual | Hasil Output Program | Kesesuaian |
| :--- | :--- | :--- | :--- |
| Jumlah Kelas (Puas : Tidak Puas) | 18 Puas : 2 Tidak Puas | `18` Puas : `2` Tidak Puas | **100% Sama** |
| Entropy Awal H(S) | 0,4690 | `0.469` | **100% Sama** |
| Gain Fitur 0 (`channel_name`) | 0,0441 | `0.0441` | **100% Sama** |
| Gain Fitur 1 (`category`) | 0,2690 | `0.269` | **100% Sama** |
| Gain Fitur 2 (`Tenure Bucket`) | 0,0814 | `0.0814` | **100% Sama** |
| Gain Fitur 3 (`Agent Shift`) | 0,1345 | `0.1345` | **100% Sama** |
| Simpul Akar (Root Node) | Fitur 1 (`category`) | `{1: ...}` | **100% Sama** |
| Cabang Kedua pada `category = 6` | Fitur 3 (`Agent Shift`) | `6: {3: {2: 1, 3: 0, 5: 0}}` | **100% Sama** |
| Akurasi Uji 20 Data | 20/20 = 100,00% | `1.0000 (100.00%)` | **100% Sama** |
| RMSE Uji 20 Data | √(0/20) = 0,0000 | `0.0000` | **100% Sama** |

#### 2. Analisis Perbandingan Performa: Mengapa 20 Data Mencapai Akurasi 100%, Sedangkan 10.000 Data Mencapai 82,05%?
1. **Kesesuaian Algoritma dan Perhitungan Manual:**
   Seluruh nilai Entropy awal, Information Gain keempat fitur, pemilihan *Root Node* (`category`), hingga struktur pohon bertingkat yang dihasilkan fungsi `buat_tree()` terbukti **100% identik** dengan perhitungan manual.
2. **Evaluasi *Resubstitution* pada 20 Data:**
   Pada pengujian 20 data, data yang diuji sama persis dengan data yang dipakai untuk membangun pohon, serta tidak ada satupun baris data dengan fitur identik yang berbeda label. Akibatnya, pohon menghafal ke-20 baris secara sempurna dengan **Akurasi 100,00%** dan **RMSE 0,0000**.
3. **Konflik Label (*Feature Collision*) dan *Overfitting* pada 10.000 Data:**
   Dengan 4 fitur kategorikal, maksimal hanya terdapat 3 × 12 × 5 × 5 = **900 kombinasi nilai fitur unik**. Ketika jumlah data diperbesar menjadi **10.000 baris**, banyak pelanggan memiliki kombinasi 4 fitur yang sama persis tetapi memberikan penilaian kepuasan yang berbeda. Hal ini menyebabkan akurasi pada 2.000 data uji berada pada angka realistis **82,05%** (RMSE **0,4237**), serta membuktikan bahwa pembentukan pohon tanpa batas (*unpruned* hingga 352 daun) mengalami *overfitting*.

---

## 4. ANALISIS DIAGNOSTIK DAN PERBAIKAN MODEL (TAMBAHAN PADA NOTEBOOK)

Selain menjawab ke-3 soal utama, pada notebook juga dilakukan analisis diagnostik masalah dan perbaikan model Decision Tree:

### 4.1 Deteksi Outlier pada Dataset
1. **Outlier Target (`CSAT Score`):** Berdasarkan metode *Interquartile Range* (IQR) dengan Q1 = 4,0 dan Q3 = 5,0 (IQR = 1,0), batas bawah IQR adalah 2,5. Sebanyak **1.576 sampel (15,76%)** yang bernilai skor 1 dan 2 terdeteksi sebagai *statistical low outliers* karena >81% data terkonsentrasi di skor 4 dan 5.
2. **Outlier Frekuensi Kategori Langka (*Rare Categories*):** Terdapat 4 kategori pada kolom `category` dengan jumlah sampel di bawah 100 dari 10.000 baris, yaitu `Offers & Cashback` (78), `App/website` (17), `Others` (10), dan `Onboarding related` (4).
3. **Outlier Fitur Numerik (`Item_price`):** Terdapat **304 baris (19,00%)** dengan harga barang di atas batas atas IQR (> Rp 10.536).

### 4.2 Hasil Perbaikan Model (Pre-Pruning & Class Weight Balancing)
Dengan menggabungkan kategori langka (< 100 sampel ke label `'Others'`), menerapkan *Stratified Split* 80:20, memberikan bobot seimbang (`class_weight='balanced'`), serta membatasi kedalaman pohon (`max_depth=4`, `min_samples_split=20`), diperoleh peningkatan signifikan:

| Metrik Evaluasi | Model Lama (Unpruned) | Model Baru (Balanced + Pruned) | Hasil Peningkatan |
| :--- | :--- | :--- | :--- |
| **Jumlah Simpul Daun** | 297–352 daun | **15 daun** | Pohon jauh lebih sederhana dan bebas *overfitting* |
| **Deteksi Komplain (Recall Kelas 0)** | 2,39% (9 sampel) | **44,95% (169 sampel)** | Kemampuan mendeteksi pelanggan tidak puas naik ~19x lipat |
| **Macro F1-Score** | 46,88% | **52,40%** | Keseimbangan prediksi kedua kelas meningkat |

---

## KESIMPULAN

1. **Pengujian Akurasi dan RMSE (Soal 1):** Penambahan langkah pengujian dengan pembagian data 80% latih (8.000 data) dan 20% uji (2.000 data) menghasilkan **Akurasi = 0,8205 (82,05%)** dan **RMSE = 0,4237**.
2. **Penggunaan Data Berjumlah Banyak (Soal 2):** Program berhasil diuji menggunakan dataset *eCommerce Customer Service Satisfaction* dari Kaggle sebanyak **10.000 baris data**, jauh melampaui batas minimum 100 data.
3. **Perhitungan Manual dan Analisis 20 Data (Soal 3):** Perhitungan manual pada 20 data menghasilkan nilai **Entropy awal = 0,4690**, **Gain tertinggi pada fitur `category` = 0,2690**, serta **Akurasi = 100,00%** dan **RMSE = 0,0000**, yang terbukti **100% sama persis** dengan output eksekusi program di notebook.

---

## LAMPIRAN VISUALISASI

### Lampiran 1.1 — Visualisasi Diagnostik Model Decision Tree (4 Panel)
![Visualisasi Diagnostik Model Decision Tree](../laporan/visualisasi/p1_01_diagnostik_decision_tree.png)

### Lampiran 1.2 — Analisis & Deteksi Outlier Data (3 Panel)
![Deteksi Outlier Dataset Decision Tree](../laporan/visualisasi/p1_02_deteksi_outlier_dt.png)

### Lampiran 1.3 — Komparasi Perbaikan Model Decision Tree (Unpruned vs Balanced + Pruned)
![Perbaikan Model Decision Tree](../laporan/visualisasi/p1_03_perbaikan_model_dt.png)

