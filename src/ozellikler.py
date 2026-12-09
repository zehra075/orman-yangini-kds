"""
Ortak tanımlar: değişken setleri ve yalnızca ham hava ölçümlerinden türetilen
"hafıza" değişkenleri. Modelleme, SHAP ve web uygulaması bu dosyayı paylaşır.
"""
from pathlib import Path

import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
TEMIZ_VERI = KOK / "data" / "processed" / "orman_yangini_temiz.csv"

# Yağışın "kayda değer" sayılacağı eşik (mm). FWI sistemi FFMC için de 0,5 mm kullanır.
YAGIS_ESIGI = 0.5

HAM = ["Sicaklik", "Nem", "Ruzgar", "Yagis"]
HAFIZA = ["Son_yagistan_gun", "Yagis_3g", "Nem_dun", "Sicaklik_3g"]
FWI = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]

DEGISKEN_SETLERI = {
    "Ham": HAM,
    "Ham+Hafiza": HAM + HAFIZA,
    "Ham+FWI": HAM + FWI,
}


def hafiza_ekle(df: pd.DataFrame) -> pd.DataFrame:
    """Her bölge için tarih sırasına göre geçmiş günlere dayalı değişkenleri hesaplar.

    Son_yagistan_gun : Bugün dahil, en son >= 0,5 mm yağıştan bu yana geçen gün (yağışlı gün = 0)
    Yagis_3g         : Bugün + önceki 2 günün toplam yağışı (mm)
    Nem_dun          : Bir önceki günün bağıl nemi (%)
    Sicaklik_3g      : Bugün + önceki 2 günün ortalama sıcaklığı (°C)

    Serinin ilk günlerinde geçmiş yoktur: Nem_dun için bugünkü değer kullanılır,
    pencereler mevcut günlerle hesaplanır, Son_yagistan_gun dönemin başından sayılır
    (yani gerçek değerin alt sınırıdır).
    """
    parcalar = []
    for _, g in df.sort_values(["Bolge", "Tarih"]).groupby("Bolge", sort=False):
        g = g.copy()
        yagisli = (g["Yagis"] >= YAGIS_ESIGI).to_numpy()
        sayac, gunler = 0, []
        for y in yagisli:
            sayac = 0 if y else sayac + 1
            gunler.append(sayac)
        g["Son_yagistan_gun"] = gunler
        g["Yagis_3g"] = g["Yagis"].rolling(3, min_periods=1).sum()
        g["Nem_dun"] = g["Nem"].shift(1).fillna(g["Nem"])
        g["Sicaklik_3g"] = g["Sicaklik"].rolling(3, min_periods=1).mean()
        parcalar.append(g)
    return pd.concat(parcalar).reset_index(drop=True)


def veri_yukle() -> pd.DataFrame:
    df = pd.read_csv(TEMIZ_VERI, parse_dates=["Tarih"])
    return hafiza_ekle(df)
