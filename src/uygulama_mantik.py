"""
Web uygulamasının arayüzden bağımsız hesaplama mantığı (test edilebilir).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from karar import Eylem, KararModeli, VARSAYILAN_EYLEMLER
from ozellikler import DEGISKEN_SETLERI, YAGIS_ESIGI, veri_yukle

ANA_SET = "Ham+Hafiza"
DEGISKENLER = DEGISKEN_SETLERI[ANA_SET]

# Hazır senaryolar: Sicaklik, Nem, Ruzgar, Yagis, Son_yagistan_gun, Yagis_3g, Nem_dun, Sicaklik_3g
SENARYOLAR = {
    "Sıcak hava dalgası": dict(Sicaklik=40, Nem=25, Ruzgar=17, Yagis=0.0, Son_yagistan_gun=15,
                               Yagis_3g=0.0, Nem_dun=28, Sicaklik_3g=38.0),
    "Yağmurlu gün": dict(Sicaklik=25, Nem=85, Ruzgar=15, Yagis=8.0, Son_yagistan_gun=0,
                         Yagis_3g=12.0, Nem_dun=80, Sicaklik_3g=26.0),
    "Kuru ve rüzgârlı gün": dict(Sicaklik=33, Nem=35, Ruzgar=26, Yagis=0.0, Son_yagistan_gun=7,
                                 Yagis_3g=0.0, Nem_dun=40, Sicaklik_3g=32.0),
    "Yağmurdan sonraki sıcak gün": dict(Sicaklik=36, Nem=50, Ruzgar=15, Yagis=0.0,
                                        Son_yagistan_gun=1, Yagis_3g=1.5, Nem_dun=65,
                                        Sicaklik_3g=34.0),
    "Nemli ve serin gün": dict(Sicaklik=28, Nem=78, Ruzgar=15, Yagis=0.0, Son_yagistan_gun=2,
                               Yagis_3g=0.0, Nem_dun=78, Sicaklik_3g=28.0),
}


def model_egit(df: pd.DataFrame | None = None):
    """Ana modeli tüm veriyle eğitir (modelleme.py ve shap_analiz.py ile aynı ayarlar).
    Veri küçük olduğu için uygulama açılışında eğitmek birkaç saniye sürer ve
    kaydedilmiş dosyalarla sürüm uyumsuzluğu riskini ortadan kaldırır."""
    if df is None:
        df = veri_yukle()
    model = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=42, n_jobs=-1)
    model.fit(df[DEGISKENLER].to_numpy(), df["Yangin"].to_numpy())
    return model


def girdi_tutarli_hale_getir(g: dict) -> tuple[dict, list[str]]:
    """Kullanıcı girdisindeki mantıksal çelişkileri düzeltir ve not döndürür."""
    g = dict(g)
    notlar = []
    if g["Yagis"] >= YAGIS_ESIGI and g["Son_yagistan_gun"] != 0:
        g["Son_yagistan_gun"] = 0
        notlar.append(f"Bugün ≥ {YAGIS_ESIGI} mm yağış girildiği için 'son yağıştan beri gün' 0 alındı.")
    if g["Yagis_3g"] < g["Yagis"]:
        g["Yagis_3g"] = g["Yagis"]
        notlar.append("3 günlük yağış, bugünkü yağıştan az olamayacağı için bugünkü yağışa eşitlendi.")
    if g["Son_yagistan_gun"] >= 3 and g["Yagis_3g"] >= YAGIS_ESIGI and g["Yagis"] < YAGIS_ESIGI:
        notlar.append("Uyarı: son 3 günde yağış girildi ama son yağıştan beri ≥ 3 gün geçtiği belirtildi.")
    return g, notlar


def aralik_disi(g: dict, df: pd.DataFrame) -> list[str]:
    """Eğitim verisinde görülmemiş değerler (model bu bölgelerde tahmin yapmayı öğrenmedi)."""
    uyari = []
    for d in DEGISKENLER:
        lo, hi = df[d].min(), df[d].max()
        if not lo <= g[d] <= hi:
            uyari.append(f"{d}: {g[d]} (eğitim verisi aralığı {lo:g}–{hi:g})")
    return uyari


@dataclass
class Sonuc:
    olasilik: float
    eylem: Eylem
    eylem_indeksi: int
    esikler: list
    beklenen_maliyetler: np.ndarray


def degerlendir(model, g: dict, karar_modeli: KararModeli) -> Sonuc:
    x = np.array([[g[d] for d in DEGISKENLER]], dtype=float)
    p = float(model.predict_proba(x)[0, 1])
    i = int(karar_modeli.eylem_indeksi([p])[0])
    return Sonuc(p, karar_modeli.eylemler[i], i, karar_modeli.esikler(),
                 karar_modeli.beklenen_maliyet([p])[0])


def karar_modeli_olustur(kayip: float, maliyetler=None, etkinlikler=None) -> KararModeli:
    eylemler = []
    for k, e in enumerate(VARSAYILAN_EYLEMLER):
        eylemler.append(Eylem(e.kod, e.seviye, e.renk, e.oneri,
                              maliyetler[k] if maliyetler else e.isletme_maliyeti,
                              etkinlikler[k] if etkinlikler else e.etkinlik))
    return KararModeli(eylemler=eylemler, kayip=kayip)


def gercek_gun(df: pd.DataFrame, bolge: str, tarih) -> tuple[dict, int]:
    satir = df[(df.Bolge == bolge) & (df.Tarih == pd.Timestamp(tarih))].iloc[0]
    return {d: float(satir[d]) for d in DEGISKENLER}, int(satir.Yangin)
