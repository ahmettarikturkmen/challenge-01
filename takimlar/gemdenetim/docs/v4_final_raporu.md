# GemDenetim v4 — Final Aşaması Donanım ve Mimari Doğrulama Raporu

Bu belge, `can/v4-final-mimari` geliştirme dalında T3 Gemstone O1 (`TI AM67A / J722S`, 2× C7x DSP + MMA, 4 TOPS, Ubuntu 22.04.5 LTS, EdgeAI SDK `11_00_00`, TIDL `11_00_06_00`) gerçek donanımı üzerinde **20 Aralık 2026** oturumunda yapılan uçtan uca `v4` donanım doğrulamasını özetler. Tüm sayısal kanıtlar ham çıktı olarak [v4_donanim_sonuc.json](v4_donanim_sonuc.json), veri sızıntısı denetimi [sizinti_denetimi.json](sizinti_denetimi.json) ve TIDL derleme raporu [v4_int8_u8_hizlandirici_raporu.json](v4_int8_u8_hizlandirici_raporu.json) dosyalarında saklıdır.

> [!NOTE]
> **Ön Eleme Güvencesi:** Resmi Ön Eleme teslimi (`PR #19`, commit `a0cfa54`) bu geliştirmelerden ayrı tutularak korunmuştur. `v4` bileşenleri gerçek T3-GEM-O1 donanımında doğrulanıp Final aşamasına hazır mimari temel olarak bu dalda birleştirilmiştir.

---

## 1. Özet Donanım Karşılaştırma Tablosu (Gerçek T3-GEM-O1 Ölçümleri, 117 Test Görüntüsü)

| Yapılandırma | Donanım Kullanımı | AUROC | AP | F1 | FPR | Gerçek FPS | Kare Süresi | Tepe RAM | SoC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **v3 Taban (`float32` girdi)** | `1×C7x` (`22/22`) + `A53` CIE-Lab | **1.0000** | 1.0000 | **0.9944** | **0.0%** | 13.10 | 76.29 ms | 287.3 MB | 45.0 °C |
| **v4 Doğrudan `uint8` girdi (`1×C7x`)** | `1×C7x` (`23/23`, **0 CPU düğümü**) + `A53` | 0.9992 | — | **0.9944** | **0.0%** | **13.45** | **74.28 ms** | — | — |
| **v4 Doğrudan `uint8` (`2×C7x` paralel)** | `C7x_1 + C7x_2` (`23/23`) + `A53` | 0.9992 | — | **0.9944** | **0.0%** | **23.68** | 4.94 sn / 117 | — | — |
| **v4 3-Kollu Heterojen (`float32` PDN)** | **`C7x_1` (PDN-S) ‖ `C7x_2` (AE) ‖ `A53` (CIE-Lab)** | **1.0000** | **1.0000** | **0.9944** | **0.0%** | **12.90** | 77.43 ms | 634.4 MB* | 45.7 °C |
| **v4 3-Kollu Heterojen (`uint8` PDN)** | **`C7x_1` (`23/23` u8) ‖ `C7x_2` (`32/33` AE) ‖ `A53`** | 0.9988 | 0.9996 | **0.9944** | **0.0%** | **12.99** | **76.90 ms** | **375.7 MB** | **43.8 °C** |
| **v4 2×2 SAHI-Edge (`512×512`)** *(olumsuz bulgu)* | `2×C7x` paralel (4× `256×256` karo) | 0.9005 | 0.9713 | 0.8641 | 100%* | 5.55 | 179.84 ms | — | 49.3 °C |

*\*Not: 634.4 MB aynı süreç içinde ardışık model testlerinden kalan birikimli tepe bellektir; temiz tek süreçte 3-kollu heterojen mimarinin gerçek tepe belleği **375.7 MB** olarak ölçülmüştür.*

---

## 2. Gerçek Donanımda Doğrulanan 5 Özgün `v4` Katkısı

### 2.1. 3-Kollu Paralel Heterojen Mimari (`C7x_1` ‖ `C7x_2` ‖ `ARM A53`)
* **Amaç:** AM67A yongasındaki iki bağımsız C7x+MMA çekirdeğini ve dört çekirdekli ARM Cortex-A53 işlemcisini aynı kare üzerinde **üç farklı tamamlayıcı anomali bakış açısıyla** eşzamanlı çalıştırmak:
  1. **`C7x_1` — PDN-S (Öğretmen–Öğrenci, `22/22` veya `23/23` TIDL):** İnce yapısal doku ve geometrik kusurlar (`72.05–73.03 ms`).
  2. **`C7x_2` — TIDL-Yerli Gürültü Giderici Otokodlayıcı (`246K` parametre, `4.2 MB`, `32/33` TIDL düğümü):** Genel yapısal bütünlük ve mantıksal/büyük boşluk kusurları (**`9.97–10.74 ms`**).
  3. **`ARM Cortex-A53` — CIE-Lab İstatistiksel Renk Kolu:** Işık değişimine dayanıklı kromatik leke/boya farkı (`~2.5 ms`).
* **Gerçek Donanım Kanıtı:** `C7x_2` üzerindeki otokodlayıcı (`9.97–10.74 ms`) tamamen `C7x_1`'in (`72–73 ms`) arkasına gizlendiği için toplam kare süresi yalnızca `+0.6–1.1 ms` artmıştır (**`12.90–12.99 FPS`**, `AUROC 1.0000` / `F1 0.9944` / `0/28` FPR, temiz süreçte **`375.7 MB` RAM**, **`43.8 °C`**).
* **Mantıksal Boşluk Testi:** Yalnızca sağlam test görüntüleri üzerine rastgele `48×48` koyu kesit eklenerek (eksik parça / yırtık simülasyonu) yapılan ayrı değerlendirmede tek başına `C7x_2` otokodlayıcısı **`0.7857` AUROC** üretmiştir; Final aşamasında gerçek çok-nesneli (MVTec LOCO / eksik parça) veriyle bu kolun ayırt ediciliği doğrudan devreye alınabilecektir.
* **Hazır Çalıştırılabilirlik:** Derlenmiş `4.2 MB` otokodlayıcı paketi [`model/ae/`](../model/ae/) altında repoya eklenmiştir (`UcKolluGemDenetim` doğrudan T3-GEM-O1 üzerinde çalışır).

### 2.2. Doğrudan `uint8` Girdi + Graf İçi `Cast` (`23/23` C7x+MMA, 0 CPU Düğümü)
* **Mimari Değişiklik:** `training/tidl_uyumlu.py --uint8` ile görüntü `float32`'ye CPU'da çevrilmek yerine doğrudan `uint8 [1, 3, 256, 256]` (4× daha az DDR bant genişliği) olarak TIDL'e verilir ve ilk `Cast(FLOAT)` işlemi TIDL grafiği içine gömülür.
* **Gerçek Donanım Kanıtı:**
  * TIDL derleyici çıktısı: **`23/23` düğüm tek alt-grafikte (`subgraph_0_tidl_net.bin`), `0` CPU geri düşüşü**.
  * Ön işleme süresi `3.81 ms → 2.80 ms` (**-%26.5**), model DMA+çıkarım süresi `72.05 ms → 71.05 ms` (**-1.0 ms**), toplam `76.29 ms → 74.28 ms` (`13.10 → 13.45 FPS`, `F1 0.9944`, `0/28 FPR`).
  * **`2×C7x` paralel hız rekoru:** **`23.68 FPS`** (117 resmi test görüntüsü toplam **`4.94 saniye`**).

### 2.3. Kart Üstü ~1 Saniyede "Göster-Öğret" Saha Kalibrasyonu (`sahada_kalibre_et`)
* **Problem:** Endüstriyel hatta ürün deseni, kamera yüksekliği veya aydınlatma değiştiğinde modeli yeniden eğitmeden yalnızca 10 sağlam parça göstererek eşik ve CIE-Lab referansının güncellenmesi.
* **Gerçek Donanım Kanıtı:** `GemDenetim.sahada_kalibre_et()` fonksiyonu gerçek T3-GEM-O1 üzerinde 10 sağlam görüntü için **`1,029.3 ms` (~1.03 saniye)** içinde hem CIE-Lab referans istatistiğini hem de yeni karar eşiğini (`saglam_maks = 0.4990 → yeni_esik = 0.5239`) güvenli biçimde hesaplamıştır.

### 2.4. 256-Bit Algısal `dHash` Veri Sızıntısı Denetimi (`training/sizinti_denetle.py`)
* **Amaç:** Eğitim (`280` sağlam) ve test (`117` görüntü) kümeleri arasında kopya veya aşırı yakın görsel bulunmadığını matematiksel olarak kanıtlamak.
* **Sonuç ([sizinti_denetimi.json](sizinti_denetimi.json)):** `280 × 117 = 32,760` çiftin tamamı 256-bit `dHash` Hamming mesafesiyle tarandı. En yakın çift **`82/256` bit mesafesinde** (azami görsel benzerlik `%67.97`, sızıntı eşiği `≤ 16/256` bit). **Sıfır görsel sızıntı** kanıtlandı.

### 2.5. Kart Üstü Sensörler ve Endüstriyel Arayüzler (`HDC2010`, `ICM-20948`, `GPIO`)
* **Canlı Fiziksel Sensör (`TI HDC2010`, `I2C-3 @ 0x41`):** [`src/sistem.py`](../src/sistem.py) içine eklenen sıfır-bağımlılıklı Linux IIO okuyucu (`ortam_sensoru_hdc2010()`) gerçek `o1-11` kartından canlı ortam sıcaklığı **`35.20 °C`** ve bağıl nem **`%20.09 RH`** okumuştur (pano içi aşırı ısınma ve lens yoğuşması erken uyarısı).
* **ICM-20948 SPI Titreşim Kapısı (`src/imu_kapisi.py`) — Dürüst Donanım Raporu:** `o1-11` uzak laboratuvar kartında `/dev/spidev0.3` (`invensense,icm20948-spidev`) ve `/dev/spidev0.1` (`st,lps22df-spidev`) Device Tree düğümleri tanımlı olmakla birlikte `/boot/uEnv.txt` içinde `k3-am67a-t3-gem-o1-spidev0-2cs.dtbo` katmanı yüklüdür; Mod 0/3 ve `100 kHz–1 MHz` aralığında her iki SPI sensöründen de `0x00` dönmektedir. `ImuTitresimKapisi` bu durumu çökmeden yakalayıp güvenli `fallback` moduna geçmekte ve `demo.py --imu` akışı sorunsuz çalışmaktadır.
* **40-Pin GPIO / PLC Alarm Çıkışı (`src/gpio_cikis.py`):** `gpioset` üzerinden endüstriyel ışık kulesi/PLC röle tetiği (`--gpio-hat`) ve `demo.py` entegrasyonu eklendi ve duman testi tamamlandı.

---

## 3. Dürüst Olumsuz Mühendislik Bulgusu: `2×2` SAHI-Edge (`512×512`) Ölçek Kayması

* **Deney:** Tek karede `256×256` yerine `512×512` çözünürlüğü `2×2` karo halinde iki C7x çekirdeğine bölerek (`CiftCekirdekKaroGemDenetim`) ince kılcal kusurları (`hali_0061` gibi) daha keskin yakalamayı hedefledik.
* **Gerçek `o1-11` Sonucu:** `AUROC 0.9005`, `FPR %100` (mevcut `0.625` eşiğinde), `5.55 FPS` (`179.84 ms`). `hali_0061` skoru `6.93`'e yükselirken sağlam karoların da skoru yükseldi.
* **Kök Neden:** Mevcut `PDN-S` öğrenci-öğretmen ağırlıkları tam kare (`256×256`) ölçeğinde eğitildiği için görüntüyü `2×` büyütmek halı ilmek uzamsal frekansını iki katına çıkarmış (scale-shift) ve tüm sağlam karoları eğitim dağılımı dışına itmiştir.
* **Final Aşaması Çıkarımı:** Karolu yüksek çözünürlüklü çıkarım (`SAHI-Edge`) yalnızca tam-kare eğitilmiş modele doğrudan uygulanmamalı; Final aşamasında eğitim sırasında `512×512` görüntülerden rastgele `256×256` kesit (random crop) ile eğitilen özel bir yüksek çözünürlüklü ağırlık setiyle eşleştirilmelidir.

---

## 4. Tekrar Üretilebilirlik Komutları (T3-GEM-O1 Üzerinde)

```bash
source /opt/t3-edgeai-env
cd takimlar/gemdenetim

# 1. Veri sızıntısı denetimi (256-bit dHash)
python3 training/sizinti_denetle.py

# 2. 3-Kollu Paralel Heterojen (C7x_1 PDN-S || C7x_2 AE || A53 CIE-Lab) duman testi
python3 src/demo.py --kaynak veri/demo --gosterme --web-port 8765 --imu

# 3. Tam v4 donanım doğrulama paketi (5 deney)
python3 training/v4_donanim_testi.py --test-seti test-seti --ae-dizini model/ae
```
