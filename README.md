# Orman Yangını Risk Tahmini ve Erken Uyarı için Açıklanabilir Karar Destek Sistemi

Günlük hava ölçümlerinden orman yangını çıkma olasılığını tahmin eden, bu tahmini SHAP ile açıklayan ve beklenen maliyeti en düşük müdahale seviyesini öneren bir karar destek sistemi.

Bu depo, 9. Uluslararası Çağdaş Akademik Araştırma Konferansı'nda (ICCAR 2026, Konya) sunulan bildirinin kodunu, sonuçlarını ve web uygulamasını içerir.

**Yazarlar:** Zehra Akşahin, Cemal Aktürk — Gaziantep İslam Bilim ve Teknoloji Üniversitesi, Bilgisayar Mühendisliği Bölümü

## Sistem

1. **Tahmin:** Random Forest ile yangın olasılığı
2. **Açıklama:** SHAP (TreeExplainer) ile her tahminin değişken katkıları ve Türkçe açıklama cümlesi
3. **Karar:** Karar teorisine dayalı üç seviyeli alarm (rutin devriye / artırılmış devriye / müdahale ekiplerinin hazır tutulması)
4. **Arayüz:** Streamlit tabanlı etkileşimli web uygulaması

## Veri

[Algerian Forest Fires Dataset](https://archive.ics.uci.edu/dataset/547/algerian+forest+fires) (UCI #547, CC BY 4.0): Cezayir'in Bejaia ve Sidi-Bel Abbes bölgelerinden Haziran–Eylül 2012 dönemine ait 244 gün.

> Abid, F. (2019). Algerian Forest Fires [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5KW4N

## Klasör yapısı

```
├── app.py               Streamlit web uygulaması
├── src/                 Veri hazırlama, modelleme, SHAP ve karar katmanı kodları
├── data/                Ham ve temizlenmiş veri
├── models/              Uygulamanın kullandığı eğitilmiş model
├── results/
│   ├── eda/             Keşifsel veri analizi
│   ├── modelleme/       Model ve değişken seti karşılaştırması, bölgeler arası test
│   ├── shap/            Açıklanabilirlik analizleri
│   └── karar/           Karar politikalarının maliyet karşılaştırması
└── requirements.txt
```

## Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Başlıca sonuçlar

- Zamana göre bloklu 5 katlı çapraz doğrulamada Random Forest'ın F1 skoru: ham hava verileriyle 0,87, hafıza değişkenleriyle 0,91, FWI bileşenleriyle 0,98.
- Nemli bölgede (Bejaia) eğitilen model, daha kurak bölgedeki (Sidi-Bel Abbes) 79 yangının 23'ünü kaçırmıştır; SHAP analizi bunun yağış etkisinin iklime bağlı olmasından kaynaklandığını göstermiştir.
- Karar kuralı, modelin görmediği günlerde hiçbir yangını düşük risk seviyesine atamamış ve günlük beklenen maliyeti en iyi sabit politikaya göre %30 azaltmıştır.

## Lisans

Kod: MIT. Veri seti: CC BY 4.0 (UCI Machine Learning Repository).
