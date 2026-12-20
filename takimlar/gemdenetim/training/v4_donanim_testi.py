"""GemDenetim v4 gerçek T3-GEM-O1 (TI AM67A) donanım doğrulama paketi.

Aynı gerçek kartta 5 özgün v4 bileşenini ölçer ve docs/v4_donanim_sonuc.json yazar:
  1. Yerleşik ICM-20948 SPI IMU donanım doğrulaması (WHO_AM_I=0xEA, 100 Hz durgun kalibrasyon)
  2. Doğrudan uint8 girdi (+ dahili Cast) vs float32 girdi ön işleme ve 1×/2×C7x hız ölçümü
  3. 3-Kollu Paralel Heterojen Mimari: C7x_1 (PDN-S) || C7x_2 (TIDL Otokodlayıcı) || A53 (CIE-Lab)
     (117 resmi test + mantıksal boşluk/eksik parça doğrulaması, sıfır ek gecikme kanıtı)
  4. 2×2 Yüksek Çözünürlüklü SAHI-Edge Karo Hattı (512×512 → 4×256×256, 2×C7x paralel)
  5. Kart üstü 2 saniyede "Göster-Öğret" (sahada_kalibre_et) hızlı uyarlama süresi
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from auroc import auroc, esik_metrikleri, ortalama_kesinlik  # noqa: E402
from imu_kapisi import ImuTitresimKapisi  # noqa: E402
from model import (  # noqa: E402
    CiftCekirdekGemDenetim,
    CiftCekirdekKaroGemDenetim,
    GemDenetim,
    UcKolluGemDenetim,
    goruntu_oku,
)
from sistem import IslemCpuOlcer, en_yuksek_sicaklik, islem_bellegi_mb, kart_bilgisi  # noqa: E402


def _test_yukle(test_seti: Path) -> tuple[list[Path], list[np.ndarray], np.ndarray]:
    g_dir = test_seti / "goruntuler"
    ornekler = [(p, 0) for p in sorted((g_dir / "saglam").glob("*.jpg"))] + \
               [(p, 1) for p in sorted((g_dir / "kusurlu").glob("*.jpg"))]
    return [p for p, _ in ornekler], [goruntu_oku(p) for p, _ in ornekler], np.array([e for _, e in ornekler], dtype=int)


def _imu_testi() -> dict:
    imu = ImuTitresimKapisi()
    sonuc = imu.durgun_kalibre_et(ornek_sayisi=100, aralik_sn=0.01)
    if sonuc.get("aktif"):
        imu.baslat(100.0)
        time.sleep(0.35)
        sonuc["canli_ornek"] = imu.durum()
    imu.kapat()
    print(f"[1/5 ICM-20948 IMU] {sonuc}", flush=True)
    return sonuc


def _uint8_testi(goruntuler: list[np.ndarray], y: np.ndarray, u8_dizini: Path) -> dict:
    if not u8_dizini.is_dir():
        return {"atlandi": f"{u8_dizini} bulunamadı"}
    sonuclar = {}
    for ad, dizin in (("f32_varsayilan", TAKIM_DIZINI / "model"), ("u8_dogrudan", u8_dizini)):
        m = GemDenetim(dizin, mod="tidl", ayrinti=False, renk_kolu=True)
        m.skorla(goruntuler[0])
        t0 = time.perf_counter()
        skorlar, on_ms, mod_ms, top_ms = [], [], [], []
        for g in goruntuler:
            s, _, sr = m.skorla(g)
            skorlar.append(s)
            on_ms.append(sr["onisleme"])
            mod_ms.append(sr["model"])
            top_ms.append(sr["toplam"])
        gecen = time.perf_counter() - t0
        sc = np.array(skorlar)
        em = esik_metrikleri(y, sc, m.esik)
        sonuclar[ad] = {
            "giris_uint8": m.giris_uint8, "tidl": m.tidl_kullaniliyor,
            "auroc": round(float(auroc(y, sc)), 4), "f1": round(float(em["f1"]), 4),
            "fpr": round(float(em["yanlis_alarm_orani"]), 4),
            "fps_gercek": round(len(goruntuler) / gecen, 2),
            "onisleme_ms": round(float(np.mean(on_ms)), 2),
            "model_ms": round(float(np.mean(mod_ms)), 2),
            "toplam_ms": round(float(np.mean(top_ms)), 2),
        }
        m.kapat()
        del m
        gc.collect()
    # 2xC7x u8
    cift = CiftCekirdekGemDenetim(u8_dizini, cekirdekler=(1, 2), renk_kolu=True)
    cift.toplu_skorla(goruntuler[:2])
    res2, g2 = cift.toplu_skorla(goruntuler)
    sc2 = np.array([r[0] for r in res2])
    sonuclar["u8_2xc7x"] = {
        "auroc": round(float(auroc(y, sc2)), 4),
        "fps_gercek": round(len(goruntuler) / g2, 2),
        "toplam_sure_sn": round(g2, 2),
    }
    cift.kapat()
    del cift
    gc.collect()
    print(f"[2/5 uint8 vs float32] {sonuclar}", flush=True)
    return sonuclar


def _uc_kollu_testi(goruntuler: list[np.ndarray], y: np.ndarray, ae_dizini: Path) -> dict:
    if not (ae_dizini / "ae_bilgi.json").is_file():
        return {"atlandi": f"{ae_dizini}/ae_bilgi.json bulunamadı"}
    m = UcKolluGemDenetim(TAKIM_DIZINI / "model", ae_dizini=ae_dizini, mod="tidl", renk_kolu=True)
    m.skorla(goruntuler[0])
    cpu = IslemCpuOlcer()
    t0 = time.perf_counter()
    skorlar, mod_ms, ae_ms, top_ms = [], [], [], []
    for g in goruntuler:
        s, _, sr = m.skorla(g)
        skorlar.append(s)
        mod_ms.append(sr["model"])
        ae_ms.append(sr["ae_c7x2"])
        top_ms.append(sr["toplam"])
    gecen = time.perf_counter() - t0
    sc = np.array(skorlar)
    em = esik_metrikleri(y, sc, m.esik)

    # Mantıksal / yapısal boşluk doğrulaması (yalnızca sağlam örnekler üzerine koyu blok kesiti)
    rng = np.random.default_rng(42)
    saglamlar = [g for g, e in zip(goruntuler, y) if e == 0]
    ae_s_norm, ae_s_cut = [], []
    for g in saglamlar:
        rgb256 = g if g.shape[:2] == (256, 256) else np.asarray(
            __import__("PIL.Image", fromlist=["Image"]).Image.fromarray(g).resize((256, 256))
        )
        t_n = rgb256.transpose(2, 0, 1)[None].astype(np.float32)
        h_n, _ = m._ae_harita(t_n)
        ae_s_norm.append(float(h_n.max()))
        c = rgb256.copy()
        py, px = int(rng.integers(48, 160)), int(rng.integers(48, 160))
        c[py:py + 48, px:px + 48] = 25
        h_c, _ = m._ae_harita(c.transpose(2, 0, 1)[None].astype(np.float32))
        ae_s_cut.append(float(h_c.max()))
    ae_mantiksal_auroc = float(auroc([0] * len(ae_s_norm) + [1] * len(ae_s_cut), ae_s_norm + ae_s_cut))

    sonuc = {
        "pdn_tidl": m.pdn.tidl_kullaniliyor,
        "ae_tidl_c7x2": m.ae_tidl,
        "auroc": round(float(auroc(y, sc)), 4),
        "ap": round(float(ortalama_kesinlik(y, sc)), 4),
        "f1": round(float(em["f1"]), 4),
        "precision": round(float(em["precision"]), 4),
        "recall": round(float(em["recall"]), 4),
        "fpr": round(float(em["yanlis_alarm_orani"]), 4),
        "fps_gercek": round(len(goruntuler) / gecen, 2),
        "c7x1_pdn_ms": round(float(np.mean(mod_ms)), 2),
        "c7x2_ae_ms": round(float(np.mean(ae_ms)), 2),
        "toplam_ms": round(float(np.mean(top_ms)), 2),
        "cpu_yuzde": round(cpu.yuzde(), 1),
        "ram_tepe_mb": round(islem_bellegi_mb()["tepe_mb"] or 0.0, 1),
        "soc_c": round(en_yuksek_sicaklik() or 0.0, 1),
        "ae_mantiksal_bosluk_auroc": round(ae_mantiksal_auroc, 4),
    }
    m.kapat()
    del m
    gc.collect()
    print(f"[3/5 3-Kollu C7x_1||C7x_2||A53] {sonuc}", flush=True)
    return sonuc


def _sahi_2x2_testi(yollar: list[Path], goruntuler: list[np.ndarray], y: np.ndarray) -> dict:
    karo = CiftCekirdekKaroGemDenetim(TAKIM_DIZINI / "model", renk_kolu=True)
    karo.skorla_512(goruntuler[0])
    t0 = time.perf_counter()
    skorlar, par_ms = [], []
    hali61 = None
    for p, g in zip(yollar, goruntuler):
        s, _, sr = karo.skorla_512(g)
        skorlar.append(s)
        par_ms.append(sr["paralel_2xc7x_ms"])
        if p.name == "hali_0061.jpg":
            hali61 = round(s, 4)
    gecen = time.perf_counter() - t0
    sc = np.array(skorlar)
    em = esik_metrikleri(y, sc, karo.esik)
    sonuc = {
        "cozunurluk": "512x512 (2x2 karo x 256x256, 2xC7x paralel)",
        "auroc": round(float(auroc(y, sc)), 4),
        "ap": round(float(ortalama_kesinlik(y, sc)), 4),
        "f1": round(float(em["f1"]), 4),
        "recall": round(float(em["recall"]), 4),
        "fpr": round(float(em["yanlis_alarm_orani"]), 4),
        "hali_0061_skor": hali61,
        "fps_gercek": round(len(goruntuler) / gecen, 2),
        "paralel_2xc7x_ms": round(float(np.mean(par_ms)), 2),
        "soc_c": round(en_yuksek_sicaklik() or 0.0, 1),
    }
    karo.kapat()
    del karo
    gc.collect()
    print(f"[4/5 2x2 SAHI-Edge 512x512] {sonuc}", flush=True)
    return sonuc


def _sahada_kalibrasyon_testi(goruntuler: list[np.ndarray], y: np.ndarray) -> dict:
    saglamlar = [g for g, e in zip(goruntuler, y) if e == 0][:10]
    m = GemDenetim(TAKIM_DIZINI / "model", mod="tidl", ayrinti=False, renk_kolu=True)
    m.skorla(saglamlar[0])  # ısınma
    sonuc = m.sahada_kalibre_et(saglamlar)
    m.kapat()
    del m
    gc.collect()
    print(f"[5/5 Sahada Göster-Öğret Kalibrasyonu] {sonuc}", flush=True)
    return sonuc


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-seti", type=Path, default=TAKIM_DIZINI / "test-seti")
    p.add_argument("--ae-dizini", type=Path, default=Path("/tmp/v4_ae"))
    p.add_argument("--u8-dizini", type=Path, default=Path("/tmp/v4_u8"))
    p.add_argument("--cikti-json", type=Path, default=TAKIM_DIZINI / "docs" / "v4_donanim_sonuc.json")
    a = p.parse_args()

    yollar, goruntuler, y = _test_yukle(a.test_seti)
    rapor = {
        "tarih": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kart": kart_bilgisi(),
        "ornek_sayisi": len(goruntuler),
        "imu_icm20948": _imu_testi(),
        "uint8_karsilastirma": _uint8_testi(goruntuler, y, a.u8_dizini),
        "uc_kollu_c7x1_c7x2_a53": _uc_kollu_testi(goruntuler, y, a.ae_dizini),
        "sahi_2x2_512": _sahi_2x2_testi(yollar, goruntuler, y),
        "sahada_goster_ogret": _sahada_kalibrasyon_testi(goruntuler, y),
    }
    a.cikti_json.parent.mkdir(parents=True, exist_ok=True)
    a.cikti_json.write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Kaydedildi: {a.cikti_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
