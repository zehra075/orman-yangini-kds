"""
Adım 1b – Keşifsel veri analizi (EDA)

Çalıştırma (proje kök klasöründen):
    python src/kesifsel_analiz.py

Girdi : data/processed/orman_yangini_temiz.csv
Çıktı : results/eda/*.png ve results/eda/eda_ozet.txt
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "data" / "processed" / "orman_yangini_temiz.csv"
CIKTI = KOK / "results" / "eda"

HAM = ["Sicaklik", "Nem", "Ruzgar", "Yagis"]
FWI = ["FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]
TUM = HAM + FWI
ETIKET = {"Sicaklik": "Sıcaklık (°C)", "Nem": "Bağıl nem (%)", "Ruzgar": "Rüzgâr (km/h)",
          "Yagis": "Yağış (mm)", "FFMC": "FFMC", "DMC": "DMC", "DC": "DC",
          "ISI": "ISI", "BUI": "BUI", "FWI": "FWI"}

# Renkler: 0 = yangın yok (mavi), 1 = yangın (turuncu)
MAVI, TURUNCU = "#2a78d6", "#eb6834"
GRI_YAZI, ZEMIN = "#52514e", "#fcfcfb"
SINIF_RENK = {0: MAVI, 1: TURUNCU}
SINIF_AD = {0: "Yangın yok", 1: "Yangın var"}

plt.rcParams.update({
    "figure.facecolor": ZEMIN, "axes.facecolor": ZEMIN, "savefig.facecolor": ZEMIN,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": GRI_YAZI, "xtick.color": GRI_YAZI,
    "ytick.color": GRI_YAZI, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ebeae6", "grid.linewidth": 0.8,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def kaydet(fig, ad):
    fig.savefig(CIKTI / ad, dpi=160, bbox_inches="tight")
    plt.close(fig)


def sinif_dagilimi(df):
    tablo = df.groupby(["Bolge", "Yangin"]).size().unstack()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(tablo))
    w = 0.38
    for k, ofs in [(0, -w / 2 - 0.01), (1, w / 2 + 0.01)]:
        b = ax.bar(x + ofs, tablo[k], w, color=SINIF_RENK[k], label=SINIF_AD[k])
        ax.bar_label(b, padding=2, color=GRI_YAZI)
    ax.set_xticks(x, tablo.index)
    ax.set_ylabel("Gün sayısı")
    ax.set_title("Bölgelere göre sınıf dağılımı (Haziran–Eylül 2012)")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    kaydet(fig, "01_sinif_dagilimi.png")
    return tablo


def degisken_dagilimlari(df):
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.6))
    rng = np.random.default_rng(0)
    for ax, d in zip(axes.flat, TUM):
        veri = [df.loc[df.Yangin == k, d] for k in (0, 1)]
        bp = ax.boxplot(veri, positions=[0, 1], widths=0.5, showfliers=False,
                        patch_artist=True, medianprops=dict(color="#0b0b0b"))
        for p, k in zip(bp["boxes"], (0, 1)):
            p.set(facecolor=SINIF_RENK[k], alpha=0.25, edgecolor=SINIF_RENK[k])
        for k in (0, 1):
            ax.scatter(k + rng.uniform(-0.15, 0.15, len(veri[k])), veri[k], s=8,
                       color=SINIF_RENK[k], alpha=0.6, linewidths=0)
        ax.set_xticks([0, 1], ["Yok", "Var"])
        ax.set_title(ETIKET[d])
        ax.grid(axis="x", visible=False)
    fig.suptitle("Değişkenlerin yangın sınıfına göre dağılımı  (üst sıra: ham hava + FFMC, alt sıra: FWI bileşenleri)",
                 fontsize=11, color=GRI_YAZI)
    fig.tight_layout()
    kaydet(fig, "02_degisken_dagilimlari.png")


def korelasyon(df):
    kor = df[TUM + ["Yangin"]].corr(method="spearman")
    cmap = LinearSegmentedColormap.from_list("ayrisan", [MAVI, "#f0efec", TURUNCU])
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(kor, cmap=cmap, vmin=-1, vmax=1)
    etiketler = [ETIKET.get(c, "Yangın").split(" (")[0] for c in kor.columns]
    ax.set_xticks(range(len(kor)), etiketler, rotation=45, ha="right")
    ax.set_yticks(range(len(kor)), etiketler)
    ax.grid(False)
    for i in range(len(kor)):
        for j in range(len(kor)):
            ax.text(j, i, f"{kor.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="#0b0b0b")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    ax.set_title("Değişkenler arası korelasyon (Spearman)")
    kaydet(fig, "03_korelasyon.png")
    return kor


def zaman_serisi(df):
    fig, axes = plt.subplots(2, 1, figsize=(12, 5.6), sharex=False)
    for ax, (bolge, g) in zip(axes, df.groupby("Bolge")):
        ax.plot(g.Tarih, g.FFMC, color="#8a8984", lw=1.5, zorder=1)
        for k in (0, 1):
            s = g[g.Yangin == k]
            ax.scatter(s.Tarih, s.FFMC, color=SINIF_RENK[k], s=22, zorder=2,
                       label=SINIF_AD[k], edgecolors=ZEMIN, linewidths=1)
        ax.set_title(bolge)
        ax.set_ylabel("FFMC")
    axes[0].legend(frameon=False, loc="lower right", ncol=2)
    fig.suptitle("Günlük FFMC değeri ve yangın günleri — yangınlar ardışık dönemler halinde kümeleniyor",
                 fontsize=11, color=GRI_YAZI)
    fig.tight_layout()
    kaydet(fig, "04_zaman_serisi_ffmc.png")


def tek_degisken_esik(df):
    """Her değişken için tek bir eşikle elde edilebilecek en iyi doğruluk.
    Model kurmadan 'ayırt edicilik' hakkında kaba bir fikir verir (tüm veri üzerinde,
    iyimser bir tahmindir)."""
    sonuc = []
    y = df.Yangin.values
    for d in TUM:
        x = df[d].values
        en_iyi = (0, None, None)
        for t in np.unique(x):
            for yon in (1, -1):
                tahmin = (yon * x >= yon * t).astype(int)
                dog = (tahmin == y).mean()
                if dog > en_iyi[0]:
                    en_iyi = (dog, t, ">=" if yon == 1 else "<=")
        sonuc.append(dict(Degisken=d, Dogruluk=en_iyi[0], Kural=f"{d} {en_iyi[2]} {en_iyi[1]}"))
    return pd.DataFrame(sonuc).sort_values("Dogruluk", ascending=False)


def zamansal_bagimlilik(df):
    """Etiketin bir önceki güne ne kadar bağlı olduğu (çapraz doğrulamada sızıntı riski)."""
    satir = []
    for bolge, g in df.groupby("Bolge"):
        y = g.sort_values("Tarih").Yangin.values
        ayni = (y[1:] == y[:-1]).mean()
        degisim = (y[1:] != y[:-1]).sum()
        satir.append(dict(Bolge=bolge, Ertesi_gun_ayni_sinif=ayni, Sinif_degisim_sayisi=degisim))
    return pd.DataFrame(satir)


if __name__ == "__main__":
    CIKTI.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(VERI, parse_dates=["Tarih"])

    tablo = sinif_dagilimi(df)
    degisken_dagilimlari(df)
    kor = korelasyon(df)
    zaman_serisi(df)
    esik = tek_degisken_esik(df)
    zb = zamansal_bagimlilik(df)

    ozet = df.groupby("Yangin")[TUM].median().T.rename(columns=SINIF_AD)
    bolge_ozet = df.groupby("Bolge")[TUM].mean().T

    with open(CIKTI / "eda_ozet.txt", "w", encoding="utf-8") as f:
        f.write("=== Sınıf dağılımı ===\n" + tablo.rename(columns=SINIF_AD).to_string() + "\n\n")
        f.write("=== Temel istatistikler ===\n" + df[TUM].describe().round(2).T.to_string() + "\n\n")
        f.write("=== Sınıflara göre medyan ===\n" + ozet.round(2).to_string() + "\n\n")
        f.write("=== Bölgelere göre ortalama ===\n" + bolge_ozet.round(2).to_string() + "\n\n")
        f.write("=== Yangın ile Spearman korelasyonu ===\n"
                + kor["Yangin"].drop("Yangin").sort_values().round(3).to_string() + "\n\n")
        f.write("=== Tek değişken + tek eşik ile en iyi doğruluk (tüm veri, iyimser) ===\n"
                + esik.round(3).to_string(index=False) + "\n\n")
        f.write("=== Zamansal bağımlılık ===\n" + zb.round(3).to_string(index=False) + "\n")
    print((CIKTI / "eda_ozet.txt").read_text(encoding="utf-8"))
