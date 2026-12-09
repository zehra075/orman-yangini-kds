"""
Orman Yangını Risk Tahmini ve Erken Uyarı — Açıklanabilir Karar Destek Sistemi
Streamlit web uygulaması.

Yerel çalıştırma (proje kök klasöründen, orman ortamında):
    streamlit run app.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK / "src"))

from aciklama import KISA_AD, aciklama_metni  # noqa: E402
from ozellikler import YAGIS_ESIGI, veri_yukle  # noqa: E402
from uygulama_mantik import (DEGISKENLER, SENARYOLAR, aralik_disi, degerlendir,  # noqa: E402
                             gercek_gun, girdi_tutarli_hale_getir, karar_modeli_olustur,
                             model_egit)
from karar import VARSAYILAN_EYLEMLER, VARSAYILAN_KAYIP  # noqa: E402

st.set_page_config(page_title="Orman Yangını Erken Uyarı", page_icon="🔥", layout="wide")

TURUNCU, MAVI, GRI, ZEMIN = "#eb6834", "#2a78d6", "#52514e", "#ffffff"
SEVIYE_IKON = {"Düşük": "🟢", "Orta": "🟡", "Yüksek": "🔴"}


# ------------------------------------------------------------------ önbellekli kaynaklar
@st.cache_data
def veri():
    return veri_yukle()


@st.cache_resource
def model_ve_aciklayici():
    model = model_egit(veri())
    return model, shap.TreeExplainer(model)


def shap_degerleri(aciklayici, g):
    X = pd.DataFrame([[g[d] for d in DEGISKENLER]], columns=DEGISKENLER)
    ex = aciklayici(X)
    v, b = ex.values[0], ex.base_values[0]
    if np.ndim(v) == 2:          # (değişken, sınıf) -> yangın sınıfı
        v, b = v[:, 1], b[1]
    return np.asarray(v, dtype=float), float(b)


# ------------------------------------------------------------------ durum (session_state)
VARSAYILAN_GIRDI = dict(SENARYOLAR["Nemli ve serin gün"])
for k, v in VARSAYILAN_GIRDI.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("kayip", int(VARSAYILAN_KAYIP))
st.session_state.setdefault("bilgi", None)


def senaryo_yukle(ad):
    for k, v in SENARYOLAR[ad].items():
        st.session_state[k] = v
    st.session_state.bilgi = f"Senaryo: **{ad}**"


def gercek_gun_yukle():
    g, y = gercek_gun(veri(), st.session_state.secili_bolge, st.session_state.secili_tarih)
    for k, v in g.items():
        # Tamsayı kaydırma çubukları int, diğerleri 0,1 adımlı float bekler
        st.session_state[k] = (int(round(v)) if k in ("Sicaklik", "Nem", "Ruzgar", "Nem_dun", "Son_yagistan_gun")
                               else round(float(v), 1))
    st.session_state.bilgi = (f"Gerçek gün: **{st.session_state.secili_bolge}, "
                              f"{pd.Timestamp(st.session_state.secili_tarih):%d.%m.%Y}** — "
                              f"o gün gerçekte **{'yangın çıktı' if y else 'yangın çıkmadı'}**")


def girdi_degisti():
    st.session_state.bilgi = None


# ------------------------------------------------------------------ grafikler
def esik_seridi(p, esikler, eylemler):
    fig, ax = plt.subplots(figsize=(7, 0.9))
    sinir = [0, *esikler, 1]
    for k, e in enumerate(eylemler):
        if sinir[k + 1] > sinir[k]:
            ax.axvspan(sinir[k], sinir[k + 1], color=e.renk, alpha=0.35, lw=0)
            ax.text((sinir[k] + sinir[k + 1]) / 2, 0.5, e.seviye, ha="center", va="center",
                    fontsize=9, color="#0b0b0b")
    ax.axvline(p, color="#0b0b0b", lw=2.5)
    ax.plot(p, 1.0, marker="v", color="#0b0b0b", ms=10, clip_on=False)
    for t in esikler:
        ax.text(t, -0.35, f"{t:.2f}".replace(".", ","), ha="center", va="top", fontsize=8, color=GRI)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_alpha(0)
    return fig


def shap_grafigi(v, b, g, p):
    sira = np.argsort(np.abs(v))
    etiket = [f"{KISA_AD[DEGISKENLER[i]]} = " + f"{g[DEGISKENLER[i]]:g}".replace(".", ",") for i in sira]
    deger = v[sira]
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(v) + 1.2))
    ax.set_axisbelow(True)
    ax.barh(range(len(v)), deger, color=[TURUNCU if x > 0 else MAVI for x in deger], height=0.6)
    for y, x in enumerate(deger):
        ax.text(x, y, f" {x:+.2f} ".replace(".", ","), va="center",
                ha="left" if x >= 0 else "right", fontsize=8.5, color=GRI)
    ax.set_yticks(range(len(v)), etiket, fontsize=9)
    ax.axvline(0, color="#8a8984", lw=0.8)
    lim = max(0.05, np.abs(deger).max() * 1.35)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Yangın olasılığına katkı (SHAP)")
    ax.set_title(f"Ortalama gün: %{b * 100:.0f}  →  bu gün: %{p * 100:.0f}", fontsize=10, color=GRI)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#ebeae6")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ kenar çubuğu: girdiler
df = veri()
with st.sidebar:
    st.header("Hava koşulları")
    st.caption("Hazır senaryolar")
    for ad in SENARYOLAR:
        st.button(ad, on_click=senaryo_yukle, args=(ad,))

    st.divider()
    st.slider("Sıcaklık (°C)", 20, 45, key="Sicaklik", on_change=girdi_degisti)
    st.slider("Bağıl nem (%)", 15, 100, key="Nem", on_change=girdi_degisti)
    st.slider("Rüzgâr hızı (km/h)", 0, 35, key="Ruzgar", on_change=girdi_degisti)
    st.slider("Bugünkü yağış (mm)", 0.0, 20.0, step=0.1, format="%.1f", key="Yagis", on_change=girdi_degisti)
    st.slider("Son yağıştan beri geçen gün", 0, 50, key="Son_yagistan_gun", on_change=girdi_degisti,
              help=f"En son ≥ {YAGIS_ESIGI} mm yağışlı günden bu yana geçen gün sayısı (bugün yağışlıysa 0).")
    with st.expander("Önceki günler (gelişmiş)"):
        st.slider("Son 3 günün toplam yağışı (mm)", 0.0, 40.0, step=0.1, format="%.1f", key="Yagis_3g",
                  on_change=girdi_degisti, help="Bugün dahil.")
        st.slider("Dünkü bağıl nem (%)", 15, 100, key="Nem_dun", on_change=girdi_degisti)
        st.slider("Son 3 günün ort. sıcaklığı (°C)", 20.0, 45.0, step=0.1, format="%.1f", key="Sicaklik_3g",
                  on_change=girdi_degisti, help="Bugün dahil.")

    with st.expander("Veri setinden gerçek bir gün yükle"):
        st.selectbox("Bölge", sorted(df.Bolge.unique()), key="secili_bolge")
        tarihler = df[df.Bolge == st.session_state.secili_bolge].Tarih.dt.date.tolist()
        st.selectbox("Tarih", tarihler, key="secili_tarih", format_func=lambda d: d.strftime("%d.%m.%Y"))
        st.button("Bu günü yükle", on_click=gercek_gun_yukle)

    st.header("Karar ayarları")
    st.select_slider("Kaçırılan yangının maliyeti (L)", options=[2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100],
                     key="kayip",
                     help="Rutin devriyedeyken çıkan bir yangının maliyeti; birim = bir günlük "
                          "artırılmış devriyenin ek maliyeti. Arttıkça alarm eşikleri düşer.")
    with st.expander("Eylem maliyetleri ve etkinlikleri"):
        maliyetler, etkinlikler = [], []
        for e in VARSAYILAN_EYLEMLER:
            c1, c2 = st.columns(2)
            maliyetler.append(c1.number_input(f"{e.seviye}: maliyet", 0.0, 50.0, e.isletme_maliyeti,
                                              0.5, key=f"c_{e.kod}"))
            etkinlikler.append(c2.number_input(f"{e.seviye}: etkinlik", 0.0, 1.0, e.etkinlik, 0.05,
                                               key=f"e_{e.kod}"))

# ------------------------------------------------------------------ hesaplama
model, aciklayici = model_ve_aciklayici()
ham_girdi = {d: st.session_state[d] for d in DEGISKENLER}
girdi, notlar = girdi_tutarli_hale_getir(ham_girdi)
km = karar_modeli_olustur(float(st.session_state.kayip), maliyetler, etkinlikler)
sonuc = degerlendir(model, girdi, km)
v, b = shap_degerleri(aciklayici, girdi)

# ------------------------------------------------------------------ ana alan
st.markdown("## 🔥 Orman Yangını Erken Uyarı")
st.caption("Orman yangını risk tahmini ve erken uyarı için açıklanabilir karar destek sistemi — "
           "Random Forest + SHAP + maliyete duyarlı karar kuralı")

sekme_sim, sekme_perf, sekme_hakkinda = st.tabs(["Simülasyon", "Model performansı", "Hakkında"])

with sekme_sim:
    if st.session_state.bilgi:
        st.info(st.session_state.bilgi)
    for n in notlar:
        st.caption(f"ℹ️ {n}")
    disari = aralik_disi(girdi, df)
    if disari:
        st.warning("Bazı değerler modelin eğitildiği veri aralığının dışında; tahmin güvenilir "
                   "olmayabilir: " + "; ".join(disari))

    sol, sag = st.columns([1, 1.15], gap="large")
    with sol:
        st.subheader("Sonuç")
        e = sonuc.eylem
        st.markdown(
            f"""<div style="border-left:8px solid {e.renk};background:{e.renk}1f;padding:14px 18px;
            border-radius:6px;margin-bottom:8px">
            <div style="font-size:15px;color:{GRI}">Yangın olasılığı</div>
            <div style="font-size:44px;font-weight:700;line-height:1.1">%{sonuc.olasilik * 100:.0f}</div>
            <div style="font-size:20px;font-weight:600;margin-top:6px">{SEVIYE_IKON[e.seviye]} {e.seviye} risk</div>
            <div style="font-size:15px;margin-top:4px"><b>Önerilen eylem:</b> {e.oneri}</div>
            </div>""", unsafe_allow_html=True)
        st.pyplot(esik_seridi(sonuc.olasilik, sonuc.esikler, km.eylemler))
        t1, t2 = sonuc.esikler
        st.caption(f"Eşikler (L = {km.kayip:g}): Düşük < {t1:.2f} ≤ Orta < {t2:.2f} ≤ Yüksek".replace(".", ","))

        with st.expander("Neden bu eylem? Beklenen maliyetler"):
            tablo = pd.DataFrame({
                "Seviye": [f"{SEVIYE_IKON[x.seviye]} {x.seviye}" for x in km.eylemler],
                "Eylem": [x.oneri for x in km.eylemler],
                "Beklenen maliyet": sonuc.beklenen_maliyetler.round(2),
            })
            st.dataframe(tablo, hide_index=True)
            st.caption("Beklenen maliyet = işletme maliyeti + olasılık × (1 − etkinlik) × L. "
                       "En düşük beklenen maliyetli eylem önerilir.")

    with sag:
        st.subheader("Açıklama")
        st.markdown(aciklama_metni(v, [girdi[d] for d in DEGISKENLER], DEGISKENLER, sonuc.olasilik))
        st.pyplot(shap_grafigi(v, b, girdi, sonuc.olasilik))
        st.caption("Turuncu çubuklar riski artıran, mavi çubuklar riski azaltan etkenlerdir. "
                   "Çubukların toplamı, ortalama günden bu güne olan olasılık farkını verir.")

with sekme_perf:
    sonuc_kok = KOK / "results"
    st.subheader("AS1/AS2 — Model ve değişken seti karşılaştırması")
    f = sonuc_kok / "modelleme" / "as1_as2_sonuclar.csv"
    if f.exists():
        r = pd.read_csv(f)
        r["Doğrulama"] = r["Sema"].map({"Bloklu": "Zamana göre bloklu", "Tabakali": "Tabakalı"})
        for metrik, ad in [("F1_mean", "F1"), ("ROC_AUC_mean", "ROC-AUC")]:
            st.markdown(f"**{ad}** (5 katlı çapraz doğrulama ortalaması)")
            pv = r.pivot_table(index=["Doğrulama", "Set"], columns="Model", values=metrik).round(3)
            st.dataframe(pv)
    for alt, dosya, aciklama in [
        ("modelleme", "as1_as2_karsilastirma.png", None),
        ("modelleme", "as3_bolgeler_arasi.png", "AS3 — Bölgeler arası genelleme"),
        ("shap", "01_onem_karsilastirma.png", "Genel değişken önemi (SHAP)"),
        ("shap", "05_as3_bolge_farki.png", "AS3 — Kaçırılan yangınların nedeni"),
        ("karar", "03_politika_karsilastirma.png", "AS4 — Karar politikalarının maliyeti"),
        ("karar", "02_esik_duyarlilik.png", "AS4 — Eşiklerin maliyete duyarlılığı"),
    ]:
        yol = sonuc_kok / alt / dosya
        if yol.exists():
            if aciklama:
                st.subheader(aciklama)
            st.image(str(yol))

with sekme_hakkinda:
    st.markdown("""
**Amaç.** Günlük hava ölçümlerinden orman yangını çıkma olasılığını tahmin etmek, bu tahminin
nedenini açıklamak ve karar vericiye maliyete duyarlı bir eylem önerisi sunmak.

**Veri.** Algerian Forest Fires Dataset (UCI #547, CC BY 4.0): Cezayir'in Bejaia ve
Sidi-Bel Abbes bölgelerinden Haziran–Eylül 2012 dönemine ait 244 gün.

**Model.** Random Forest (500 ağaç). Girdiler: dört ham hava ölçümü (sıcaklık, nem, rüzgâr,
yağış) ve yalnızca ham ölçümlerden türetilen dört "hafıza" değişkeni (son yağıştan beri geçen
gün, 3 günlük yağış, dünkü nem, 3 günlük ortalama sıcaklık). FWI indeksleri sahada her zaman
hesaplanamadığı için uygulamada kullanılmamıştır.

**Açıklama.** SHAP (TreeExplainer) ile her tahmin, değişkenlerin olasılığa katkılarına ayrıştırılır.

**Karar kuralı.** Her eylemin işletme maliyeti ve yangın kaybını azaltma etkinliği tanımlanır;
tahmin edilen olasılıkta beklenen maliyeti en düşük eylem önerilir. Alarm eşikleri bu
tanımdan türetilir; kenar çubuğundan değiştirilebilir.

**Sınırlılıklar.** Veri küçüktür ve tek bir yaz sezonunu kapsar; maliyet değerleri
gösterim amaçlı varsayımlardır. Bu uygulama bir araştırma prototipidir, operasyonel
kararlar için tek başına kullanılmamalıdır.
""")
