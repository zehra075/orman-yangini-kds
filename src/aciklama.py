"""
SHAP değerlerinden okunabilir Türkçe açıklama üretir.
Hem SHAP analizinde hem de web uygulamasında kullanılır.
"""
import re

import numpy as np

# Değişkenlerin kısa Türkçe adları (grafik eksenleri için)
KISA_AD = {
    "Sicaklik": "Sıcaklık", "Nem": "Nem", "Ruzgar": "Rüzgâr", "Yagis": "Yağış",
    "Son_yagistan_gun": "Son yağıştan beri gün", "Yagis_3g": "3 günlük yağış",
    "Nem_dun": "Dünkü nem", "Sicaklik_3g": "3 günlük ort. sıcaklık",
    "FFMC": "FFMC", "DMC": "DMC", "DC": "DC", "ISI": "ISI", "BUI": "BUI", "FWI": "FWI",
}


def deger_metni(degisken: str, v: float) -> str:
    """Bir değişkenin değerini cümle içinde kullanılacak biçimde yazar (Türkçe ondalık virgül)."""
    return re.sub(r"(\d)\.(\d)", r"\1,\2", _metin(degisken, v))


def _metin(degisken: str, v: float) -> str:
    if degisken == "Sicaklik":
        return f"sıcaklık {v:.0f} °C"
    if degisken == "Nem":
        return f"nem %{v:.0f}"
    if degisken == "Ruzgar":
        return f"rüzgâr {v:.0f} km/h"
    if degisken == "Yagis":
        return "yağış yok" if v == 0 else f"yağış {v:.1f} mm"
    if degisken == "Son_yagistan_gun":
        return "bugün yağış var" if v == 0 else f"son yağıştan beri {v:.0f} gün geçmiş"
    if degisken == "Yagis_3g":
        return "son 3 günde yağış yok" if v == 0 else f"son 3 günde {v:.1f} mm yağış"
    if degisken == "Nem_dun":
        return f"dünkü nem %{v:.0f}"
    if degisken == "Sicaklik_3g":
        return f"3 günlük ort. sıcaklık {v:.1f} °C"
    return f"{degisken} {v:.1f}"


def _sayi(x: float) -> str:
    """Olasılık puanı farkını Türkçe ondalık ile yazar: +0,21"""
    return f"{x:+.2f}".replace(".", ",")


def aciklama_metni(shap_satiri, degerler, degiskenler, olasilik, n=2, esik=0.01) -> str:
    """Tek bir gün için açıklama cümlesi.

    shap_satiri : o günün pozitif sınıf (yangın) SHAP değerleri (olasılık ölçeğinde)
    degerler    : o günün değişken değerleri (aynı sırada)
    olasilik    : modelin tahmin ettiği yangın olasılığı
    n           : en fazla kaç artıran / azaltan değişken yazılacak
    esik        : bundan küçük katkılar yazılmaz
    """
    s = np.asarray(shap_satiri, dtype=float)
    d = np.asarray(degerler, dtype=float)
    sira = np.argsort(-np.abs(s))
    artiran = [i for i in sira if s[i] > esik][:n]
    azaltan = [i for i in sira if s[i] < -esik][:n]

    parcalar = [f"Tahmin edilen yangın olasılığı %{olasilik * 100:.0f}."]
    if artiran:
        ogeler = ", ".join(f"{deger_metni(degiskenler[i], d[i])} ({_sayi(s[i])})" for i in artiran)
        parcalar.append(f"Riski en çok artıran: {ogeler}.")
    if azaltan:
        ogeler = ", ".join(f"{deger_metni(degiskenler[i], d[i])} ({_sayi(s[i])})" for i in azaltan)
        parcalar.append(f"Riski azaltan: {ogeler}.")
    return " ".join(parcalar)
