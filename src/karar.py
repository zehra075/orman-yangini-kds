"""
Karar katmanı: yangın olasılığını beklenen maliyeti en düşük eyleme dönüştürür.
Hem AS4 analizinde hem de web uygulamasında kullanılır.

Model
-----
Her eylem a için:
    isletme_maliyeti c_a : eylemin bir günlük maliyeti (yangın olsa da olmasa da ödenir)
    etkinlik e_a         : yangın çıkarsa kaybın ne kadarını önlediği (0–1)
Yangın kaybı L (rutin devriyedeki bir yangının maliyeti, aynı birimde).

    Maliyet(a | yangın yok) = c_a
    Maliyet(a | yangın var) = c_a + (1 - e_a) * L
    Beklenen maliyet(a | p) = c_a + p * (1 - e_a) * L

Beklenen maliyet p'ye göre doğrusal olduğundan, en ucuz eylem p arttıkça
rutin -> artırılmış -> müdahale sırasıyla değişir; geçiş noktaları eşiklerdir:
    t1 = (c_art - c_rut) / ((e_art - e_rut) * L)
    t2 = (c_mud - c_art) / ((e_mud - e_art) * L)
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Eylem:
    kod: str
    seviye: str
    renk: str
    oneri: str
    isletme_maliyeti: float
    etkinlik: float


# Varsayılan değerler (göreli birim: 1 = bir günlük artırılmış devriyenin ek maliyeti)
VARSAYILAN_EYLEMLER = [
    Eylem("rutin", "Düşük", "#0ca30c", "Rutin devriye", 0.0, 0.0),
    Eylem("artirilmis", "Orta", "#fab219",
          "Devriye sıklığını artır, gözetleme kulelerini uyar", 1.0, 0.5),
    Eylem("mudahale", "Yüksek", "#d03b3b",
          "Müdahale ekiplerini hazır tut, ormana giriş kısıtlaması öner", 4.0, 0.9),
]
VARSAYILAN_KAYIP = 10.0  # Rutin devriyede kaçırılan bir yangının maliyeti


@dataclass
class KararModeli:
    eylemler: list = field(default_factory=lambda: list(VARSAYILAN_EYLEMLER))
    kayip: float = VARSAYILAN_KAYIP

    def maliyet_matrisi(self) -> np.ndarray:
        """Satır: eylem, sütun: [yangın yok, yangın var]."""
        return np.array([[e.isletme_maliyeti, e.isletme_maliyeti + (1 - e.etkinlik) * self.kayip]
                         for e in self.eylemler])

    def beklenen_maliyet(self, p) -> np.ndarray:
        """p: olasılık(lar). Dönüş: (len(p), eylem sayısı)."""
        p = np.atleast_1d(np.asarray(p, dtype=float))
        C = self.maliyet_matrisi()
        return (1 - p)[:, None] * C[:, 0] + p[:, None] * C[:, 1]

    def eylem_indeksi(self, p) -> np.ndarray:
        return self.beklenen_maliyet(p).argmin(1)

    def esikler(self) -> list:
        """Ardışık eylemler arasındaki geçiş olasılıkları. Bir eylem hiçbir p için
        en ucuz değilse (baskın değilse) eşik listesinde iki komşu eşik çakışır."""
        C = self.maliyet_matrisi()
        egim = C[:, 1] - C[:, 0]
        t = []
        for i in range(len(C) - 1):
            t.append(float(np.clip((C[i + 1, 0] - C[i, 0]) / (egim[i] - egim[i + 1]), 0, 1)))
        # Baskın olmayan orta eylem varsa eşikleri düzelt (monoton olmalı)
        for i in range(1, len(t)):
            if t[i] < t[i - 1]:
                orta = (C[i + 1, 0] - C[i - 1, 0]) / (egim[i - 1] - egim[i + 1])
                t[i - 1] = t[i] = float(np.clip(orta, 0, 1))
        return t

    def karar(self, p: float) -> Eylem:
        return self.eylemler[int(self.eylem_indeksi([p])[0])]

    def gerceklesen_maliyet(self, p, y) -> np.ndarray:
        """Gerçek sonuç y biliniyorken seçilen eylemlerin günlük maliyeti."""
        C = self.maliyet_matrisi()
        return C[self.eylem_indeksi(p), np.asarray(y, dtype=int)]
