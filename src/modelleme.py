"""
Adım 2 – Risk tahmini modelleri (AS1, AS2, AS3)

AS1/AS2: 3 model (LR, RF, XGBoost) x 3 değişken seti (Ham, Ham+Hafiza, Ham+FWI)
         x 2 doğrulama şeması:
           - Tabakalı 5 katlı CV (5 tekrar)  -> önerideki standart yaklaşım
           - Zamana göre bloklanmış 5 katlı CV -> ardışık günlerin sızıntısını önler
AS3    : Bir bölgede eğit, diğer bölgede test et (her iki yön).

Çalıştırma (proje kök klasöründen):
    python src/modelleme.py

Çıktılar: results/modelleme/
    as1_as2_sonuclar.csv     – her kombinasyon için ortalama ± std metrikler
    as1_as2_katlar.csv       – kat bazında ham sonuçlar
    as3_bolgeler_arasi.csv   – bölgeler arası genelleme
    oof_olasiliklar.csv      – bloklu CV'de katdışı (out-of-fold) olasılıklar (AS4 için)
    *.png                    – özet grafikler
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ozellikler import DEGISKEN_SETLERI, KOK, veri_yukle

CIKTI = KOK / "results" / "modelleme"
TOHUM = 42
K = 5
TEKRAR = 5
TAMPON_GUN = 3  # Bloklu CV'de test bloğuna komşu bu kadar gün eğitimden çıkarılır

try:
    from xgboost import XGBClassifier
    XGB_VAR = True
except ImportError:
    XGB_VAR = False
    warnings.warn("xgboost kurulu değil; XGBoost atlanacak. Kurmak için: pip install xgboost")


def modeller():
    m = {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "RF": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                     random_state=TOHUM, n_jobs=-1),
    }
    if XGB_VAR:
        m["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, colsample_bytree=0.8,
                                     eval_metric="logloss", random_state=TOHUM, n_jobs=-1)
    return m


def metrikler(y, p, esik=0.5):
    t = (p >= esik).astype(int)
    return dict(
        Dogruluk=accuracy_score(y, t),
        F1=f1_score(y, t, zero_division=0),
        Duyarlilik=recall_score(y, t, zero_division=0),
        Kesinlik=precision_score(y, t, zero_division=0),
        ROC_AUC=roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        Brier=brier_score_loss(y, p),
    )


# ---------------------------------------------------------------- katlar
def tabakali_katlar(df):
    rskf = RepeatedStratifiedKFold(n_splits=K, n_repeats=TEKRAR, random_state=TOHUM)
    # Tabakalama hem sınıfa hem bölgeye göre yapılır
    tabaka = df["Bolge"] + "_" + df["Yangin"].astype(str)
    for i, (egitim, test) in enumerate(rskf.split(df, tabaka)):
        yield i // K, i % K, egitim, test


def bloklu_katlar(df):
    """Her bölgenin 122 günü 5 ardışık bloğa bölünür; k. kat = her iki bölgenin k. bloğu.
    Test bloğuna ±TAMPON_GUN içindeki günler eğitimden çıkarılır (hafıza değişkenleri
    ve otokorelasyon yoluyla bilgi sızmasın diye)."""
    blok = np.empty(len(df), dtype=int)
    gun_sira = np.empty(len(df), dtype=int)
    for _, g in df.groupby("Bolge"):
        idx = g.sort_values("Tarih").index.to_numpy()
        blok[idx] = np.concatenate(
            [np.full(len(p), k) for k, p in enumerate(np.array_split(idx, K))])
        gun_sira[idx] = np.arange(len(idx))
    for k in range(K):
        test = np.where(blok == k)[0]
        egitim_maske = blok != k
        for bolge in df["Bolge"].unique():
            b = (df["Bolge"] == bolge).to_numpy()
            tsira = gun_sira[test[b[test]]]
            yakin = b & (gun_sira >= tsira.min() - TAMPON_GUN) & (gun_sira <= tsira.max() + TAMPON_GUN)
            egitim_maske &= ~yakin
        yield 0, k, np.where(egitim_maske)[0], test


# ---------------------------------------------------------------- AS1 / AS2
def capraz_dogrulama(df):
    satirlar, oof = [], []
    y = df["Yangin"].to_numpy()
    semalar = {"Tabakali": tabakali_katlar, "Bloklu": bloklu_katlar}
    for sema_ad, uretici in semalar.items():
        for set_ad, degiskenler in DEGISKEN_SETLERI.items():
            X = df[degiskenler].to_numpy()
            for model_ad, model in modeller().items():
                for tekrar, kat, egitim, test in uretici(df):
                    m = clone(model).fit(X[egitim], y[egitim])
                    p = m.predict_proba(X[test])[:, 1]
                    satirlar.append(dict(Sema=sema_ad, Set=set_ad, Model=model_ad,
                                         Tekrar=tekrar, Kat=kat, N_egitim=len(egitim),
                                         **metrikler(y[test], p)))
                    if sema_ad == "Bloklu":
                        oof.append(pd.DataFrame(dict(
                            Tarih=df["Tarih"].iloc[test].dt.date, Bolge=df["Bolge"].iloc[test],
                            Set=set_ad, Model=model_ad, Kat=kat, Yangin=y[test], Olasilik=p)))
            print(f"  {sema_ad:9s} {set_ad:11s} tamam")
    return pd.DataFrame(satirlar), pd.concat(oof, ignore_index=True)


def ozetle(katlar):
    metrik = ["Dogruluk", "F1", "Duyarlilik", "Kesinlik", "ROC_AUC", "Brier"]
    # Tabakalı CV'de önce her tekrarın ortalaması alınır, std tekrarlar arası değil katlar arasıdır
    oz = katlar.groupby(["Sema", "Set", "Model"])[metrik].agg(["mean", "std"])
    oz.columns = [f"{m}_{s}" for m, s in oz.columns]
    sira = {"Ham": 0, "Ham+Hafiza": 1, "Ham+FWI": 2}
    oz = oz.reset_index()
    oz["_s"] = oz["Set"].map(sira)
    return oz.sort_values(["Sema", "_s", "Model"]).drop(columns="_s")


# ---------------------------------------------------------------- AS3
def bolgeler_arasi(df):
    satirlar = []
    y = df["Yangin"].to_numpy()
    bolgeler = df["Bolge"].unique()
    for set_ad, degiskenler in DEGISKEN_SETLERI.items():
        X = df[degiskenler].to_numpy()
        for model_ad, model in modeller().items():
            for kaynak in bolgeler:
                hedef = [b for b in bolgeler if b != kaynak][0]
                e = (df["Bolge"] == kaynak).to_numpy()
                t = (df["Bolge"] == hedef).to_numpy()
                m = clone(model).fit(X[e], y[e])
                p = m.predict_proba(X[t])[:, 1]
                satirlar.append(dict(Set=set_ad, Model=model_ad, Egitim=kaynak, Test=hedef,
                                     **metrikler(y[t], p)))
    return pd.DataFrame(satirlar)


# ---------------------------------------------------------------- grafikler
RENK = {"LR": "#2a78d6", "RF": "#eb6834", "XGBoost": "#1baf7a"}
GRI, ZEMIN = "#52514e", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": ZEMIN, "axes.facecolor": ZEMIN, "savefig.facecolor": ZEMIN,
    "axes.edgecolor": "#c9c8c2", "axes.labelcolor": GRI, "xtick.color": GRI, "ytick.color": GRI,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ebeae6", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
})
SET_SIRA = ["Ham", "Ham+Hafiza", "Ham+FWI"]


def grafik_as1_as2(oz):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharey=True)
    for i, metrik in enumerate(["F1", "ROC_AUC"]):
        for j, sema in enumerate(["Tabakali", "Bloklu"]):
            ax = axes[i, j]
            d = oz[oz.Sema == sema]
            modeller_ = list(d.Model.unique())
            for mi, model in enumerate(modeller_):
                dm = d[d.Model == model].set_index("Set").loc[SET_SIRA]
                ypos = np.arange(3) + (mi - (len(modeller_) - 1) / 2) * 0.22
                ax.errorbar(dm[f"{metrik}_mean"], ypos, xerr=dm[f"{metrik}_std"], fmt="o",
                            ms=7, color=RENK[model], ecolor=RENK[model], elinewidth=1.5,
                            capsize=0, label=model)
            ax.set_yticks(range(3), SET_SIRA)
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            ax.set_xlim(0.5, 1.01)
            baslik = "Tabakalı CV" if sema == "Tabakali" else "Zamana göre bloklu CV"
            ax.set_title(f"{metrik.replace('_', '-')} — {baslik}")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.suptitle("AS1/AS2: Model ve değişken seti karşılaştırması (ortalama ± std, eşik 0,5)",
                 color=GRI)
    fig.tight_layout()
    fig.savefig(CIKTI / "as1_as2_karsilastirma.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def grafik_as3(as3, oz):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    bloklu = oz[oz.Sema == "Bloklu"]
    for ax, (egitim, d) in zip(axes, as3.groupby("Egitim")):
        test = d.Test.iloc[0]
        modeller_ = list(d.Model.unique())
        for mi, model in enumerate(modeller_):
            dm = d[d.Model == model].set_index("Set").loc[SET_SIRA]
            ypos = np.arange(3) + (mi - (len(modeller_) - 1) / 2) * 0.22
            ax.scatter(dm["F1"], ypos, s=55, color=RENK[model], label=model, zorder=3)
            ref = bloklu[bloklu.Model == model].set_index("Set").loc[SET_SIRA, "F1_mean"]
            ax.scatter(ref, ypos, s=55, facecolors="none", edgecolors=RENK[model], zorder=2)
            for x0, x1, yy in zip(ref, dm["F1"], ypos):
                ax.plot([x0, x1], [yy, yy], color=RENK[model], lw=1, alpha=0.5, zorder=1)
        ax.set_yticks(range(3), SET_SIRA)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0.3, 1.01)
        ax.set_xlabel("F1")
        ax.set_title(f"{egitim} → {test}")
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("AS3: Bölgeler arası genelleme (dolu = diğer bölgede test, boş = bloklu CV referansı)",
                 color=GRI)
    fig.tight_layout()
    fig.savefig(CIKTI / "as3_bolgeler_arasi.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    CIKTI.mkdir(parents=True, exist_ok=True)
    df = veri_yukle()
    print(f"Veri: {len(df)} gün | Modeller: {', '.join(modeller())}")

    print("AS1/AS2 çapraz doğrulama...")
    katlar, oof = capraz_dogrulama(df)
    oz = ozetle(katlar)
    katlar.to_csv(CIKTI / "as1_as2_katlar.csv", index=False)
    oz.round(4).to_csv(CIKTI / "as1_as2_sonuclar.csv", index=False)
    oof.to_csv(CIKTI / "oof_olasiliklar.csv", index=False)

    print("AS3 bölgeler arası...")
    as3 = bolgeler_arasi(df)
    as3.round(4).to_csv(CIKTI / "as3_bolgeler_arasi.csv", index=False)

    grafik_as1_as2(oz)
    grafik_as3(as3, oz)

    pd.set_option("display.width", 160)
    goster = ["Dogruluk", "F1", "Duyarlilik", "ROC_AUC", "Brier"]
    print("\n=== AS1/AS2 (ortalama) ===")
    print(oz[["Sema", "Set", "Model"] + [f"{m}_mean" for m in goster]].round(3).to_string(index=False))
    print("\n=== AS3 ===")
    print(as3[["Set", "Model", "Egitim", "Test"] + goster].round(3).to_string(index=False))
    print(f"\nÇıktılar: {CIKTI.relative_to(KOK)}")
