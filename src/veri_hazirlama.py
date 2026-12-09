"""
Adım 1a – Veri hazırlama
Algerian Forest Fires (UCI #547) ham CSV dosyasını temiz, analize hazır bir tabloya dönüştürür.

Çalıştırma (proje kök klasöründen):
    python src/veri_hazirlama.py

Girdi : data/raw/Algerian_forest_fires_dataset_UPDATE.csv
Çıktı : data/processed/orman_yangini_temiz.csv
"""
from pathlib import Path
import io
import zipfile

import pandas as pd

KOK = Path(__file__).resolve().parents[1]
HAM_KLASOR = KOK / "data" / "raw"
HAM_CSV = HAM_KLASOR / "Algerian_forest_fires_dataset_UPDATE.csv"
ZIP_YOLU = KOK / "algerian+forest+fires+dataset.zip"
CIKTI = KOK / "data" / "processed" / "orman_yangini_temiz.csv"

BOLGE_BASLIKLARI = {
    "Bejaia Region Dataset": "Bejaia",
    "Sidi-Bel Abbes Region Dataset": "Sidi-Bel Abbes",
}


def ham_metni_oku() -> str:
    """Ham CSV'yi okur; yoksa proje kökündeki zip'ten çıkarır."""
    if not HAM_CSV.exists():
        HAM_KLASOR.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ZIP_YOLU) as z:
            z.extract(HAM_CSV.name, HAM_KLASOR)
    return HAM_CSV.read_text(encoding="utf-8")


def bolgelere_ayir(metin: str) -> pd.DataFrame:
    """Dosya iki bölgeyi alt alta, araya başlık satırları koyarak içeriyor.
    Satırları dolaşıp her veri satırına bölge etiketini ekleriz."""
    satirlar, bolge, baslik = [], None, None
    for satir in metin.splitlines():
        s = satir.strip()
        if not s:
            continue
        if s.rstrip(",") in BOLGE_BASLIKLARI:
            bolge = BOLGE_BASLIKLARI[s.rstrip(",")]
            continue
        if s.startswith("day"):
            baslik = [c.strip() for c in s.split(",")]
            continue
        satirlar.append((bolge, s))

    kayitlar = []
    for bolge, s in satirlar:
        alanlar = [a.strip() for a in s.split(",")]
        # Bilinen hata: Sidi-Bel Abbes 14.07.2012 satırında DC ve ISI
        # "14.6 9" olarak tek hücreye birleşmiş, satır 13 alan içeriyor.
        if len(alanlar) == len(baslik) - 1:
            i = baslik.index("DC")
            dc, isi = alanlar[i].split()
            alanlar = alanlar[:i] + [dc, isi] + alanlar[i + 1:]
            print(f"  Düzeltildi: {bolge} {'/'.join(alanlar[:3])}  DC={dc}, ISI={isi}")
        kayitlar.append(dict(zip(baslik, alanlar), Bolge=bolge))
    return pd.DataFrame(kayitlar)


def temizle(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={
        "Temperature": "Sicaklik", "RH": "Nem", "Ws": "Ruzgar", "Rain": "Yagis",
        "Classes": "Sinif",
    })
    sayisal = ["day", "month", "year", "Sicaklik", "Nem", "Ruzgar", "Yagis",
               "FFMC", "DMC", "DC", "ISI", "BUI", "FWI"]
    df[sayisal] = df[sayisal].apply(pd.to_numeric, errors="raise")

    df["Sinif"] = df["Sinif"].str.strip().str.lower()
    assert set(df["Sinif"]) == {"fire", "not fire"}, set(df["Sinif"])
    df["Yangin"] = (df["Sinif"] == "fire").astype(int)

    df["Tarih"] = pd.to_datetime(dict(year=df.year, month=df.month, day=df.day))
    df = df.drop(columns=["day", "month", "year", "Sinif"])
    df = df.sort_values(["Bolge", "Tarih"]).reset_index(drop=True)

    sira = ["Tarih", "Bolge", "Sicaklik", "Nem", "Ruzgar", "Yagis",
            "FFMC", "DMC", "DC", "ISI", "BUI", "FWI", "Yangin"]
    return df[sira]


def kontrol_et(df: pd.DataFrame) -> None:
    assert len(df) == 244, len(df)
    assert df.isna().sum().sum() == 0
    assert (df.groupby("Bolge").size() == 122).all()
    assert not df.duplicated(["Bolge", "Tarih"]).any()
    assert df["Yangin"].sum() == 138, df["Yangin"].sum()


if __name__ == "__main__":
    print("Ham veri okunuyor...")
    df = temizle(bolgelere_ayir(ham_metni_oku()))
    kontrol_et(df)
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CIKTI, index=False)
    print(f"Tamam: {len(df)} satır, {df.shape[1]} sütun -> {CIKTI.relative_to(KOK)}")
    print(df.groupby("Bolge")["Yangin"].agg(gun="size", yangin="sum"))
