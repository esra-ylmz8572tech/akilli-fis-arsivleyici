# Akıllı Fiş ve Fatura Arşivleyici

Python ve OpenCV kullanılarak geliştirilmiş; eğik ve gölgeli çekilmiş alışveriş fişlerini otomatik olarak düzelten, marka logosunu tanıyan ve toplam tutar satırını kırparak marka bazlı klasörlere arşivleyen uçtan uca bilgisayarlı görü (Computer Vision) projesidir.

---

## Temel Özellikler

* **Otomatik Eğiklik Düzeltme ve Netleştirme (`src/scanner.py`):** Canny kenar tespiti ve Olasılıksal Hough Dönüşümü (`cv2.HoughLinesP`) ile fişin eğim açısını hesaplayarak görüntüyü dik konuma getirir. CLAHE kontrast dengeleme ve keskinleştirme filtreleriyle gölgeli ve silik yazıları okunaklı hale getirir.
* **Marka Logosu Tanıma (`src/classifier.py`):** `SIFT` ve `ORB` anahtar nokta dedektörleri ile `BFMatcher` (Lowe's Ratio Test) kullanarak kırışık veya açılı çekilmiş fişlerdeki mağaza logosunu referans logolarla eşleştirir.
* **Toplam Tutar Satırı Ayıklama (`src/extractor.py`):** `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) yöntemiyle fiş üzerindeki `TOPLAM` başlığını tespit eder ve tutar rakamını da kapsayacak şekilde ilgili satırı kırpar.
* **Otomatik Klasörleme (`main.py`):** İşlenen her fişi tespit edilen marka adına göre `output/arsiv/<marka>/` dizinine düzenli dosya adlarıyla kaydeder.

---

## Kullanılan Teknolojiler

* **Python 3.10+**
* **OpenCV (`opencv-python`):** Görüntü işleme, geometrik dönüşümler, özellik çıkarımı ve şablon eşleştirme
* **NumPy:** Matris operasyonları ve açı istatistikleri

---

## Proje Yapısı

```text
akilli-fis-arsivleyici/
├── data/
│   ├── raw_receipts/       # İşlenecek ham fiş fotoğrafları
│   ├── logos/              # Referans mağaza logoları (örn: bim.jpg)
│   └── templates/          # Aranacak kelime şablonları (örn: toplam.png)
├── output/
│   └── arsiv/              # Markaya göre sınıflandırılmış çıktılar
├── src/
│   ├── __init__.py
│   ├── scanner.py          # HoughLinesP eğiklik düzeltme ve CLAHE netleştirme
│   ├── classifier.py       # SIFT / ORB marka logosu tanıma
│   └── extractor.py        # matchTemplate toplam tutar satırı kırpma
├── main.py                 # Tüm modülleri çalıştıran ana arşivleme hattı
├── requirements.txt        # Proje bağımlılıkları
└── README.md
```

---

## Kurulum

1. Depoyu bilgisayarınıza klonlayın:
   ```bash
   git clone https://github.com/esra-ylmz8572tech/akilli-fis-arsivleyici.git
   cd akilli-fis-arsivleyici
   ```

2. Sanal ortam (virtual environment) oluşturun ve aktif edin:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. Gerekli kütüphaneleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

---

## Kullanım

1. İşlemek istediğiniz fiş fotoğraflarını `data/raw_receipts/` klasörüne ekleyin.
2. Tanınmasını istediğiniz mağaza logolarını `data/logos/` klasörüne (örneğin `bim.jpg`) koyun.
3. Ana arşivleme hattını çalıştırın:
   ```bash
   python main.py
   ```

İşlem tamamlandığında düzeltilmiş fiş görselleri ve kırpılmış toplam tutar kesitleri `output/arsiv/<marka_adi>/` klasöründe oluşturulacaktır.