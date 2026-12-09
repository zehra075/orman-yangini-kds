"""
Adım 3 – Açıklanabilirlik (SHAP)

Ana model     : Random Forest, Ham+Hafiza değişkenleri (web uygulamasında kullanılacak)
Referans model: Random Forest, Ham+FWI değişkenleri

Üretilenler (results/shap/):
  01_onem_karsilastirma.png   – genel önem: ortalama |SHAP| (iki model yan yana)
  02_beeswarm_<set>.png       – her gün, her değişkenin katkısı ve yönü
  03_bagimlilik.png           – en önemli 4 değişken: değer arttıkça katkı nasıl değişiyor
  04_ornek_gun_<n>.png        – seçilmiş 3 gün için "bu gün neden riskli?" (waterfall)
  05_as3_bolge_farki.png      – AS3: Bejaia'da eğitilen model Sidi-Bel Abbes'te neden yangın kaçırıyor
  shap_ozet.txt               – sayısal özet ve örnek açıklama cümleleri
Kaydedilen modeller (models/): web uygulaması için eğitilmiş RF modelleri

Çalıştırma (proje kök klasöründen, orman ortamında):
    python src/shap_analiz.py
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier

from aciklama import KISA_AD, aciklama_metni
from ozellikler import DEGISKEN_SETLERI, KOK, veri_yukle

CIKTI = KOK / "results" / "shap"
MODEL_KLASOR = KOK / "models"
TOHUM = 42
ANA_SET, REF_SET = "Ham+Hafiza", "Ham+FWI"

MAVI, TURUNCU, YESIL = "#2a78d6", "#eb6834", "#1baf7a"
GRI, ZEMIN = "#52514e", "#fcfcfb"
BOLGE_RENK = {"Bejaia": MAVI, "Sidi-Bel Abbes": TURUNCU}
plt.rcParams.update({
    "figure.facecolor": ZEMIN, "axes.facecolor": ZEMIN, "savefig.facecolor": ZEMIN,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": GRI, "xtick.color": GRI, "ytick.color": GRI,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ebeae6", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})


def rf():
    """modelleme.py ile aynı ayarlar."""
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                  random_state=TOHUM, n_jobs=-1)


def shap_hesapla(model, X: pd.DataFrame) -> shap.Explanation:
    """Pozitif sınıfın (yangın) SHAP değerlerini olasılık ölçeğinde döndürür.
    RF için TreeExplainer kesin (yaklaşıksız) SHAP değerleri verir."""
    ex = shap.TreeExplainer(model)(X)
    if ex.values.ndim == 3:            # (gün, değişken, sınıf) -> yangın sınıfı
        ex = ex[:, :, 1]
    ex.feature_names = [KISA_AD[c] for c in X.columns]
    return ex


def kaydet(fig, ad):
    fig.savefig(CIKTI / ad, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ genel önem
def onem_tablosu(ex, degiskenler):
    return pd.Series(np.abs(ex.values).mean(0), index=degiskenler).sort_values(ascending=False)


def grafik_onem(onemler):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (ad, s) in zip(axes, onemler.items()):
        s = s.sort_values()
        renk = [YESIL if c in DEGISKEN_SETLERI["Ham"] else MAVI for c in s.index]
        ax.barh([KISA_AD[c] for c in s.index], s.values, color=renk, height=0.6)
        for y, v in enumerate(s.values):
            ax.text(v, y, f" {v:.3f}", va="center", color=GRI, fontsize=8.5)
        ax.set_title(f"RF — {ad}")
        ax.set_xlabel("Ortalama |SHAP| (olasılık puanı)")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, s.max() * 1.2)
    fig.suptitle("Genel değişken önemi  (yeşil: ham ölçüm, mavi: türetilmiş değişken)", color=GRI)
    fig.tight_layout()
    kaydet(fig, "01_onem_karsilastirma.png")


def grafik_beeswarm(ex, ad):
    shap.plots.beeswarm(ex, max_display=12, show=False, color_bar_label="Değişken değeri")
    fig = plt.gcf()
    ceviri = {"High": "Yüksek", "Low": "Düşük", "Feature value": "Değişken değeri"}
    for ax in fig.axes:  # renk çubuğu ayrı bir eksendir; etiketleri orada değiştirilir
        etiketler = [t.get_text() for t in ax.get_yticklabels()]
        if any(e in ceviri for e in etiketler):
            ax.set_yticks(ax.get_yticks(), [ceviri.get(e, e) for e in etiketler])
        if ax.get_ylabel() in ceviri:
            ax.set_ylabel(ceviri[ax.get_ylabel()])
    fig.set_size_inches(8, 0.45 * ex.values.shape[1] + 1.5)
    plt.title(f"RF — {ad}: her nokta bir gün", color=GRI)
    plt.xlabel("SHAP değeri (yangın olasılığına katkı)")
    kaydet(fig, f"02_beeswarm_{ad.replace('+', '_').lower()}.png")


def grafik_bagimlilik(ex, X, bolge, onem):
    en_onemli = list(onem.index[:4])
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, d in zip(axes, en_onemli):
        j = list(X.columns).index(d)
        for b, renk in BOLGE_RENK.items():
            m = (bolge == b).to_numpy()
            ax.scatter(X[d].to_numpy()[m], ex.values[m, j], s=14, color=renk, alpha=0.7,
                       linewidths=0, label=b)
        ax.axhline(0, color="#8a8984", lw=0.8)
        ax.set_xlabel(KISA_AD[d])
        ax.set_title(KISA_AD[d])
    axes[0].set_ylabel("SHAP (olasılığa katkı)")
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("En önemli 4 değişken: değer değiştikçe yangın riskine katkı (ana model)", color=GRI)
    fig.tight_layout()
    kaydet(fig, "03_bagimlilik.png")


# ------------------------------------------------------------------ tek gün
def ornek_gunler(p, y):
    """Açıklama için 3 gün: en yüksek riskli yangın günü, kararsız (0,5'e en yakın) gün
    ve en düşük riskli gün."""
    yangin = np.where(y == 1)[0]
    return {
        "yuksek_risk": int(yangin[np.argmax(p[yangin])]),
        "sinirda": int(np.argmin(np.abs(p - 0.5))),
        "dusuk_risk": int(np.argmin(p)),
    }


def grafik_waterfall(ex, i, baslik, dosya):
    shap.plots.waterfall(ex[i], max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 4.8)
    plt.title(baslik, color=GRI, fontsize=10)
    kaydet(fig, dosya)


# ------------------------------------------------------------------ AS3
def as3_analizi(df, degiskenler):
    """Bejaia'da eğitilen ana modelin Sidi-Bel Abbes'teki SHAP değerleri."""
    e = (df.Bolge == "Bejaia").to_numpy()
    t = ~e
    model = rf().fit(df.loc[e, degiskenler].to_numpy(), df.loc[e, "Yangin"])
    Xt = df.loc[t, degiskenler]
    yt = df.loc[t, "Yangin"].to_numpy()
    p = model.predict_proba(Xt.to_numpy())[:, 1]
    ex = shap_hesapla(model, Xt)
    kacan = (yt == 1) & (p < 0.5)
    j = degiskenler.index("Son_yagistan_gun")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    yangin_gunleri = [df.loc[(df.Bolge == b) & (df.Yangin == 1), "Son_yagistan_gun"] for b in BOLGE_RENK]
    bp = ax.boxplot(yangin_gunleri, positions=[0, 1], widths=0.5, showfliers=False,
                    patch_artist=True, medianprops=dict(color="#0b0b0b"))
    rng = np.random.default_rng(0)
    for k, (b, renk) in enumerate(BOLGE_RENK.items()):
        bp["boxes"][k].set(facecolor=renk, alpha=0.25, edgecolor=renk)
        v = yangin_gunleri[k]
        ax.scatter(k + rng.uniform(-0.15, 0.15, len(v)), v, s=10, color=renk, alpha=0.7, linewidths=0)
    ax.set_xticks([0, 1], list(BOLGE_RENK))
    ax.set_ylabel("Son yağıştan beri gün")
    ax.set_title("Yangın günlerinde son yağıştan beri geçen süre")
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    x = Xt["Son_yagistan_gun"].to_numpy()
    ax.scatter(x[yt == 0], ex.values[yt == 0, j], s=14, color="#b5b4ae", label="Yangın yok", linewidths=0)
    ax.scatter(x[(yt == 1) & ~kacan], ex.values[(yt == 1) & ~kacan, j], s=14, color=TURUNCU,
               label="Yangın – yakalandı", linewidths=0)
    ax.scatter(x[kacan], ex.values[kacan, j], s=40, facecolors="none", edgecolors="#d03b3b",
               linewidths=1.5, label="Yangın – KAÇIRILDI")
    ax.axhline(0, color="#8a8984", lw=0.8)
    ax.set_xlabel("Son yağıştan beri gün")
    ax.set_ylabel("SHAP (olasılığa katkı)")
    ax.set_title("Bejaia modeli, Sidi-Bel Abbes günlerinde")
    ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("AS3: Bölgeler arası aktarımda kaçırılan yangınlar", color=GRI)
    fig.tight_layout()
    kaydet(fig, "05_as3_bolge_farki.png")

    kacan_df = df.loc[t].assign(Olasilik=p)[kacan]
    katki = pd.DataFrame(ex.values[kacan], columns=degiskenler).mean().sort_values()
    return dict(
        n_yangin=int(yt.sum()), n_kacan=int(kacan.sum()),
        kacan_medyan_son_yagis=float(kacan_df.Son_yagistan_gun.median()),
        yakalanan_medyan_son_yagis=float(
            np.median(df.loc[t].Son_yagistan_gun.to_numpy()[(yt == 1) & ~kacan])),
        kacanlarda_ort_katki=katki,
    )


# ------------------------------------------------------------------ ana akış
if __name__ == "__main__":
    CIKTI.mkdir(parents=True, exist_ok=True)
    MODEL_KLASOR.mkdir(parents=True, exist_ok=True)
    df = veri_yukle()
    y = df["Yangin"].to_numpy()

    onemler, aciklamalar, sonuc = {}, {}, {}
    for ad in (ANA_SET, REF_SET):
        degiskenler = DEGISKEN_SETLERI[ad]
        X = df[degiskenler]
        model = rf().fit(X.to_numpy(), y)
        dosya = MODEL_KLASOR / f"rf_{ad.replace('+', '_').lower()}.joblib"
        joblib.dump(model, dosya)
        print(f"Model kaydedildi: {dosya.relative_to(KOK)}")

        ex = shap_hesapla(model, X)
        p = model.predict_proba(X.to_numpy())[:, 1]
        # Kontrol: SHAP toplamı + taban değer = tahmin olasılığı
        fark = np.abs(ex.values.sum(1) + ex.base_values - p).max()
        print(f"  {ad}: SHAP toplam kontrolü, en büyük fark = {fark:.2e}")
        onemler[ad] = onem_tablosu(ex, degiskenler)
        sonuc[ad] = (model, ex, p, X)
        grafik_beeswarm(ex, ad)

    grafik_onem(onemler)
    _, ex, p, X = sonuc[ANA_SET]
    grafik_bagimlilik(ex, X, df["Bolge"], onemler[ANA_SET])

    secim = ornek_gunler(p, y)
    for n, (etiket, i) in enumerate(secim.items(), 1):
        gun = df.iloc[i]
        baslik = (f"{gun.Bolge}, {gun.Tarih:%d.%m.%Y} — gerçek: "
                  f"{'yangın var' if gun.Yangin else 'yangın yok'}, tahmin: %{p[i] * 100:.0f}")
        grafik_waterfall(ex, i, baslik, f"04_ornek_gun_{n}_{etiket}.png")
        aciklamalar[etiket] = (baslik, aciklama_metni(ex.values[i], X.iloc[i].to_numpy(),
                                                      list(X.columns), p[i]))

    as3 = as3_analizi(df, DEGISKEN_SETLERI[ANA_SET])

    meta = dict(ana_model=f"rf_{ANA_SET.replace('+', '_').lower()}.joblib",
                degiskenler={ad: DEGISKEN_SETLERI[ad] for ad in (ANA_SET, REF_SET)},
                taban_oran=float(y.mean()))
    (MODEL_KLASOR / "model_bilgi.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")

    with open(CIKTI / "shap_ozet.txt", "w", encoding="utf-8") as f:
        for ad, s in onemler.items():
            f.write(f"=== Genel önem: RF {ad} (ortalama |SHAP|) ===\n{s.round(4).to_string()}\n\n")
        f.write("=== Örnek gün açıklamaları (ana model) ===\n")
        for etiket, (baslik, metin) in aciklamalar.items():
            f.write(f"[{etiket}] {baslik}\n  {metin}\n")
        f.write("\n=== AS3: Bejaia'da eğitilen model, Sidi-Bel Abbes'te ===\n")
        f.write(f"Yangın günü: {as3['n_yangin']}, kaçırılan: {as3['n_kacan']}\n")
        f.write(f"Kaçırılan yangınlarda son yağıştan beri gün (medyan): "
                f"{as3['kacan_medyan_son_yagis']:.1f}\n")
        f.write(f"Yakalanan yangınlarda son yağıştan beri gün (medyan): "
                f"{as3['yakalanan_medyan_son_yagis']:.1f}\n")
        f.write("Kaçırılan yangınlarda değişkenlerin ortalama SHAP katkısı:\n"
                + as3["kacanlarda_ort_katki"].round(3).to_string() + "\n")

    print("\n" + (CIKTI / "shap_ozet.txt").read_text(encoding="utf-8"))
    print(f"Çıktılar: {CIKTI.relative_to(KOK)}  |  Modeller: {MODEL_KLASOR.relative_to(KOK)}")
