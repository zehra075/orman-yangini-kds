"""
Adım 4 – Karar katmanı ve alarm eşikleri (AS4)

Veri: bloklu CV'nin katdışı olasılıkları (results/modelleme/oof_olasiliklar.csv), RF modeli.
Bunlar modelin eğitimde görmediği günlere verdiği tahminlerdir; eşik değerlendirmesi dürüsttür.

Çalıştırma (proje kök klasöründen):
    python src/karar_analizi.py

Çıktılar: results/karar/
  01_beklenen_maliyet.png      – karar teorisinin mantığı: eylemlerin beklenen maliyet doğruları
  02_esik_duyarlilik.png       – yangın kaybı L değiştikçe eşikler nasıl kayar
  03_politika_karsilastirma.png– farklı politikaların gerçekleşen günlük maliyeti
  04_kalibrasyon.png           – olasılıklar ne kadar güvenilir (güvenilirlik diyagramı)
  karar_ozet.txt, politika_maliyetleri.csv, esik_duyarlilik.csv
"""
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from karar import KararModeli
from ozellikler import KOK

OOF = KOK / "results" / "modelleme" / "oof_olasiliklar.csv"
CIKTI = KOK / "results" / "karar"
MODEL = "RF"
ANA_SET = "Ham+Hafiza"
SETLER = ["Ham", "Ham+Hafiza", "Ham+FWI"]
KAYIPLAR = [5, 10, 20, 50]

GRI, ZEMIN = "#52514e", "#fcfcfb"
SET_RENK = {"Ham": "#2a78d6", "Ham+Hafiza": "#eb6834", "Ham+FWI": "#1baf7a"}
plt.rcParams.update({
    "figure.facecolor": ZEMIN, "axes.facecolor": ZEMIN, "savefig.facecolor": ZEMIN,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": GRI, "xtick.color": GRI, "ytick.color": GRI,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ebeae6", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def kaydet(fig, ad):
    fig.savefig(CIKTI / ad, dpi=160, bbox_inches="tight")
    plt.close(fig)


def esikle_eylem(p, t1, t2):
    """Sabit eşiklerle eylem indeksi: 0 rutin, 1 artırılmış, 2 müdahale."""
    p = np.asarray(p)
    return np.where(p >= t2, 2, np.where(p >= t1, 1, 0))


def politika_maliyeti(km, eylem, y):
    C = km.maliyet_matrisi()
    return C[eylem, np.asarray(y, dtype=int)].mean()


def veri_optimal_esikler(km, p, y,
                         izgara=np.append(np.round(np.arange(0.0, 1.0001, 0.02), 2), 1.01)):
    """Katdışı veride gerçekleşen maliyeti en aza indiren (t1, t2) – iyimser.
    1,01 eşiği "bu eylem hiç kullanılmaz" anlamına gelir (p = 1,0 olan günler için gerekli)."""
    en_iyi = (np.inf, None, None)
    for t1, t2 in itertools.combinations_with_replacement(izgara, 2):
        m = politika_maliyeti(km, esikle_eylem(p, t1, t2), y)
        if m < en_iyi[0] - 1e-12:
            en_iyi = (m, t1, t2)
    return en_iyi


def politikalar(km, p, y):
    t1, t2 = km.esikler()
    m_opt, o1, o2 = veri_optimal_esikler(km, p, y)
    sonuc = {
        "Her gün rutin": politika_maliyeti(km, np.zeros(len(p), int), y),
        "Her gün müdahale": politika_maliyeti(km, np.full(len(p), 2), y),
        "Öneri eşikleri (0,30 / 0,70)": politika_maliyeti(km, esikle_eylem(p, 0.30, 0.70), y),
        "Karar teorisi": politika_maliyeti(km, km.eylem_indeksi(p), y),
        "Veri-optimal eşikler (iyimser)": m_opt,
        # Sonucu önceden bilen karar verici: her gün o sonuç için en ucuz eylemi seçer
        "Mükemmel bilgi (alt sınır)": km.maliyet_matrisi().min(0)[np.asarray(y, dtype=int)].mean(),
    }
    return sonuc, (t1, t2), (o1, o2)


# ------------------------------------------------------------------ grafikler
def grafik_beklenen_maliyet(km):
    p = np.linspace(0, 1, 201)
    E = km.beklenen_maliyet(p)
    t1, t2 = km.esikler()
    fig, ax = plt.subplots(figsize=(8, 4.4))
    sinirlar = [0, t1, t2, 1]
    for k, e in enumerate(km.eylemler):
        ax.axvspan(sinirlar[k], sinirlar[k + 1], color=e.renk, alpha=0.10, lw=0)
        ax.plot(p, E[:, k], color=e.renk, lw=2, label=f"{e.seviye}: {e.oneri.split(',')[0]}")
    ax.plot(p, E.min(1), color="#0b0b0b", lw=1, ls="--", label="Seçilen eylemin maliyeti")
    for t in (t1, t2):
        ax.axvline(t, color=GRI, lw=0.8)
        ax.text(t, 0.2, f" {t:.2f}".replace(".", ","), color=GRI, va="bottom", fontweight="bold")
    ax.set_xlabel("Tahmin edilen yangın olasılığı p")
    ax.set_ylabel("Beklenen maliyet (göreli birim)")
    ax.set_title(f"Karar kuralı: her p için en ucuz eylem (yangın kaybı L = {km.kayip:g})")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_xlim(0, 1)
    kaydet(fig, "01_beklenen_maliyet.png")


def grafik_esik_duyarlilik(df):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    km = KararModeli()
    ax.fill_between(df.L, 0, df.t1, color=km.eylemler[0].renk, alpha=0.15, lw=0, label="Düşük")
    ax.fill_between(df.L, df.t1, df.t2, color=km.eylemler[1].renk, alpha=0.20, lw=0, label="Orta")
    ax.fill_between(df.L, df.t2, 1, color=km.eylemler[2].renk, alpha=0.15, lw=0, label="Yüksek")
    ax.plot(df.L, df.t1, color="#0b0b0b", lw=1.5)
    ax.plot(df.L, df.t2, color="#0b0b0b", lw=1.5)
    ax.set_xscale("log")
    ax.set_xticks(KAYIPLAR + [100], [str(k) for k in KAYIPLAR + [100]])
    ax.set_xlim(df.L.min(), df.L.max())
    ax.set_ylim(0, 1)
    ax.set_xlabel("Yangın kaybı L (artırılmış devriyenin 1 günlük maliyetine göre, log ölçek)")
    ax.set_ylabel("Olasılık eşiği")
    ax.set_title("Kaçırılan yangının maliyeti arttıkça alarm eşikleri düşer")
    ax.legend(frameon=False, loc="upper right", title="Alarm seviyesi")
    kaydet(fig, "02_esik_duyarlilik.png")


def grafik_politikalar(tablo):
    d = tablo[tablo.Set == ANA_SET].pivot(index="Politika", columns="L", values="Gunluk_maliyet")
    sira = ["Her gün rutin", "Her gün müdahale", "Öneri eşikleri (0,30 / 0,70)", "Karar teorisi",
            "Veri-optimal eşikler (iyimser)", "Mükemmel bilgi (alt sınır)"]
    d = d.loc[sira]
    fig, axes = plt.subplots(1, len(KAYIPLAR), figsize=(15, 3.8), sharey=True)
    for ax, L in zip(axes, KAYIPLAR):
        v = d[L].to_numpy()
        renk = ["#c9c8c2", "#c9c8c2", "#86b6ef", "#eb6834", "#2a78d6", "#8a8984"]
        ax.barh(range(len(v)), v, color=renk, height=0.6)
        for i, x in enumerate(v):
            ax.text(x, i, f" {x:.2f}".replace(".", ","), va="center", fontsize=8.5, color=GRI)
        ax.set_yticks(range(len(v)), sira)
        ax.invert_yaxis()
        ax.set_xlim(0, v.max() * 1.25)
        ax.set_title(f"L = {L}")
        ax.set_xlabel("Ortalama günlük maliyet")
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Politika karşılaştırması — RF {ANA_SET}, katdışı tahminler (düşük = iyi)", color=GRI)
    fig.tight_layout()
    kaydet(fig, "03_politika_karsilastirma.png")


def grafik_kalibrasyon(oof):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    ax.plot([0, 1], [0, 1], color="#8a8984", lw=1, ls="--", label="Mükemmel kalibrasyon")
    kutular = np.linspace(0, 1, 6)
    for s in SETLER:
        d = oof[(oof.Model == MODEL) & (oof.Set == s)]
        k = np.clip(np.digitize(d.Olasilik, kutular) - 1, 0, len(kutular) - 2)
        g = d.groupby(k).agg(p=("Olasilik", "mean"), y=("Yangin", "mean"), n=("Yangin", "size"))
        ax.plot(g.p, g.y, "-", color=SET_RENK[s], lw=1.5, alpha=0.8, label=s)
        ax.scatter(g.p, g.y, s=12 + g.n * 1.2, color=SET_RENK[s], edgecolors=ZEMIN, zorder=3)
        for x, yy, n in zip(g.p, g.y, g.n):
            if n < 15:
                ax.annotate(f"n={n}", (x, yy), textcoords="offset points", xytext=(6, -10),
                            fontsize=7.5, color=SET_RENK[s])
    ax.set_xlabel("Tahmin edilen olasılık (kutu ortalaması)")
    ax.set_ylabel("Gerçekleşen yangın oranı")
    ax.set_title("Güvenilirlik diyagramı (RF, katdışı; nokta boyu = gün sayısı)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    kaydet(fig, "04_kalibrasyon.png")


# ------------------------------------------------------------------ ana akış
if __name__ == "__main__":
    CIKTI.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(OOF)

    satirlar, esik_satir = [], []
    for s in SETLER:
        d = oof[(oof.Model == MODEL) & (oof.Set == s)]
        p, y = d.Olasilik.to_numpy(), d.Yangin.to_numpy()
        for L in KAYIPLAR:
            km = KararModeli(kayip=L)
            sonuc, (t1, t2), (o1, o2) = politikalar(km, p, y)
            for ad, m in sonuc.items():
                satirlar.append(dict(Set=s, L=L, Politika=ad, Gunluk_maliyet=m))
            esik_satir.append(dict(Set=s, L=L, t1_teori=t1, t2_teori=t2, t1_veri=o1, t2_veri=o2))
    tablo = pd.DataFrame(satirlar)
    esikler = pd.DataFrame(esik_satir)
    tablo.round(4).to_csv(CIKTI / "politika_maliyetleri.csv", index=False)
    esikler.round(3).to_csv(CIKTI / "esik_duyarlilik.csv", index=False)

    # Sürekli L ekseni için teorik eşikler
    Ls = np.geomspace(3, 100, 200)
    duy = pd.DataFrame([dict(L=L, t1=KararModeli(kayip=L).esikler()[0],
                             t2=KararModeli(kayip=L).esikler()[1]) for L in Ls])

    km = KararModeli()
    grafik_beklenen_maliyet(km)
    grafik_esik_duyarlilik(duy)
    grafik_politikalar(tablo)
    grafik_kalibrasyon(oof)

    # Varsayılan L ile ana modelin alarm seviyesi dağılımı
    d = oof[(oof.Model == MODEL) & (oof.Set == ANA_SET)]
    seviye = np.array([e.seviye for e in km.eylemler])[km.eylem_indeksi(d.Olasilik)]
    dagilim = pd.crosstab(pd.Categorical(seviye, ["Düşük", "Orta", "Yüksek"]),
                          d.Yangin.map({0: "Yangın yok", 1: "Yangın var"}))
    dagilim.index.name = "Alarm"

    with open(CIKTI / "karar_ozet.txt", "w", encoding="utf-8") as f:
        f.write("=== Varsayılan maliyet modeli ===\n")
        for e in km.eylemler:
            f.write(f"  {e.seviye:7s} {e.kod:11s} işletme={e.isletme_maliyeti:g}  etkinlik={e.etkinlik:g}\n")
        f.write(f"  Yangın kaybı L = {km.kayip:g}\n")
        f.write("  Maliyet matrisi [yangın yok, yangın var]:\n")
        for e, r in zip(km.eylemler, km.maliyet_matrisi()):
            f.write(f"    {e.seviye:7s} {r}\n")
        f.write(f"  Teorik eşikler: t1 = {km.esikler()[0]:.3f}, t2 = {km.esikler()[1]:.3f}\n\n")
        f.write("=== Eşikler: teori vs veri-optimal (RF) ===\n" + esikler.round(3).to_string(index=False) + "\n\n")
        f.write("=== Ortalama günlük maliyet (RF) ===\n")
        f.write(tablo.pivot_table(index=["Set", "Politika"], columns="L", values="Gunluk_maliyet")
                .round(3).to_string() + "\n\n")
        # Kazanç oranı: en iyi sabit politikadan mükemmel bilgiye olan mesafenin ne kadarı kapatıldı
        pv = tablo.pivot_table(index=["Set", "L"], columns="Politika", values="Gunluk_maliyet")
        sabit = pv[["Her gün rutin", "Her gün müdahale"]].min(axis=1)
        kazanc = ((sabit - pv["Karar teorisi"]) / (sabit - pv["Mükemmel bilgi (alt sınır)"])).unstack("L")
        f.write("=== Kazanç oranı (karar teorisi): (en iyi sabit politika - KT) / (en iyi sabit - mükemmel) ===\n")
        f.write((kazanc * 100).round(1).to_string() + "\n\n")
        f.write(f"=== Alarm seviyesi dağılımı: RF {ANA_SET}, L = {km.kayip:g} (katdışı) ===\n")
        f.write(dagilim.to_string() + "\n")
    (KOK / "models").mkdir(exist_ok=True)
    (KOK / "models" / "karar_varsayilan.json").write_text(json.dumps(dict(
        kayip=km.kayip, eylemler=[e.__dict__ for e in km.eylemler], esikler=km.esikler()),
        ensure_ascii=False, indent=2), encoding="utf-8")
    print((CIKTI / "karar_ozet.txt").read_text(encoding="utf-8"))
