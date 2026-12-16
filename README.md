# Veri Madenciliği (FET445) — Grup DİVA Final Projesi

**Proje Başlığı:** Kalkış Öncesi Bilgilerle Hangi ABD İç Hat Uçuşları 15 Dakikadan Fazla Gecikir ve Varış Gecikme Süresi Ne Kadar Olur?  
**Problem Türü:** Sınıflandırma + Regresyon  
**Veri Seti:** [2015 Flight Delays and Cancellations (USDOT / Kaggle)](https://www.kaggle.com/datasets/usdot/flight-delays)

## Grup Üyeleri
| Ad Soyad | Öğrenci No | E-posta | Sorumluluk |
| :--- | :--- | :--- | :--- |
| Bünyamin KIRAÇ | 23040301018 | bunyaminkirac@stu.topkapi.edu.tr | Ortak veri hazırlığı, sızıntı temizliği, ANOVA-F & Lasso-L1 seçimi, Lojistik Regresyon, Ridge, Topluluk modelleri |
| Mehmet POYRAZ | 23040301020 | mehmetpoyraz@stu.topkapi.edu.tr | EDA & veri sözlüğü, Ağaç tabanlı öznitelik seçimi, Karar Ağacı, Random Forest, ExtraTrees, LightGBM |

## Klasör Yapısı
- `src/data_prep.py` — Bellek dostu veri yükleme, sızıntı sütunlarını çıkarma, ortak öznitelik türetme, kronolojik bölme (`random_state=42`, Ocak–Eylül eğitim / Ekim–Aralık test) ve 5 katlı `TimeSeriesSplit`
- `src/eval_utils.py` — Ortak ÇD (`ortalama ± ss`) ve tek seferlik test değerlendirme fonksiyonları
- `notebooks/01_EDA_ve_Veri_Sozlugu.ipynb` — Tam veri (5.819.079 kayıt) üzerinde veri sözlüğü ve EDA grafikleri
- `notebooks/02_Bunyamin_Modelleme.ipynb` — Bünyamin'in bireysel öznitelik seçimi ve Kukla → Temel → Topluluk modelleri
- `notebooks/03_Mehmet_Modelleme.ipynb` — Mehmet'in bireysel öznitelik seçimi ve Kukla → Temel → Topluluk modelleri
- `outputs/figures/` ve `outputs/tables/` — Üretilen grafikler ve sonuç tabloları

## Yeniden Üretilebilirlik ve Çalıştırma Sırası
1. Kaggle'dan `flights.csv`, `airlines.csv`, `airports.csv` dosyalarını indirip `data/` klasörüne koyun.
2. Bağımlılıkları kurun:
   ```bash
   pip install -r requirements.txt
   ```
3. Defterleri sırasıyla baştan sona çalıştırın:
   1. `notebooks/01_EDA_ve_Veri_Sozlugu.ipynb`
   2. `notebooks/02_Bunyamin_Modelleme.ipynb`
   3. `notebooks/03_Mehmet_Modelleme.ipynb`
