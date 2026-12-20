"""256-bit dHash görsel parmak izi ile otomatik veri sızıntısı ve yakın-kopya denetimi.

Dosya adı kontrolü tek başına farklı adla kaydedilmiş veya yeniden sıkıştırılmış kopya kareleri
yakalayamaz. Bu betik her görüntüyü 16×17 gri ölçeğe indirip yatay komşu farklarından 256-bit
algısal parmak izi (dHash) çıkarır ve eğitim+doğrulama kümesi ile test kümesi arasındaki en küçük
Hamming uzaklığını ölçer (saf NumPy + Pillow, harici paket gerektirmez).

Kullanım:
    python3 training/sizinti_denetle.py --egitim /yol/egitim_280 --test test-seti
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def dhash_256(yol: Path) -> np.ndarray:
    """256-bit (bool[256]) algısal fark parmak izi."""
    with Image.open(yol) as im:
        g = np.asarray(im.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def klasor_hashleri(klasor: Path) -> tuple[list[Path], np.ndarray]:
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTILAR)
    if not yollar:
        raise SystemExit(f"{klasor} içinde görüntü bulunamadı")
    return yollar, np.stack([dhash_256(p) for p in yollar])


def en_yakin_ciftler(y_a: list[Path], h_a: np.ndarray, y_b: list[Path], h_b: np.ndarray,
                     ust_limit: int = 5) -> tuple[int, list[dict]]:
    """h_a (M, 256) ile h_b (N, 256) arasındaki tüm Hamming uzaklıklarını hesaplar."""
    # (M, N) uzaklık matrisi — matmul ile milisaniyede kesin hesap
    a_pm = h_a.astype(np.float32) * 2.0 - 1.0
    b_pm = h_b.astype(np.float32) * 2.0 - 1.0
    mesafe = np.rint((256.0 - a_pm @ b_pm.T) * 0.5).astype(np.int32)
    min_d = int(mesafe.min())
    duz = np.argsort(mesafe.ravel())[:ust_limit]
    ciftler = []
    n_b = h_b.shape[0]
    for idx in duz:
        i, j = divmod(int(idx), n_b)
        d = int(mesafe[i, j])
        ciftler.append({
            "egitim": y_a[i].name,
            "test": y_b[j].name,
            "hamming_256": d,
            "benzerlik_yuzde": round(100.0 * (1.0 - d / 256.0), 2),
        })
    return min_d, ciftler


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egitim", type=Path, required=True, help="eğitim+doğrulama görüntü klasörü")
    p.add_argument("--test", type=Path, required=True, help="test-seti klasörü")
    p.add_argument("--esik-bit", type=int, default=16,
                   help="bu bit uzaklığı ve altı yakın-kopya/sızıntı uyarısı sayılır (varsayılan: 16/256)")
    p.add_argument("--cikti-json", type=Path, help="isteğe bağlı JSON rapor yolu")
    a = p.parse_args()

    y_eg, h_eg = klasor_hashleri(a.egitim)
    y_ts, h_ts = klasor_hashleri(a.test)
    min_d, ciftler = en_yakin_ciftler(y_eg, h_eg, y_ts, h_ts, ust_limit=5)
    sizinti = min_d <= a.esik_bit

    rapor = {
        "yontem": "256-bit dHash (16x17 gri yatay fark)",
        "egitim_goruntu": len(y_eg),
        "test_goruntu": len(y_ts),
        "karsilastirilan_cift": len(y_eg) * len(y_ts),
        "uyari_esigi_bit": a.esik_bit,
        "en_kucuk_hamming_bit": min_d,
        "maks_benzerlik_yuzde": round(100.0 * (1.0 - min_d / 256.0), 2),
        "sizinti_tespit_edildi": sizinti,
        "en_yakin_5_cift": ciftler,
    }
    print(f"256-bit dHash denetimi: {len(y_eg)} eğitim × {len(y_ts)} test = {len(y_eg)*len(y_ts):,} çift")
    print(f"En küçük Hamming uzaklığı: {min_d}/256 (maks benzerlik %{rapor['maks_benzerlik_yuzde']:.2f}) "
          f"→ {'UYARI: SIZINTI' if sizinti else 'TEMİZ (SIFIR KOPYA)'}")
    for c in ciftler[:3]:
        print(f"  {c['egitim']} ↔ {c['test']}: {c['hamming_256']}/256 (%{c['benzerlik_yuzde']})")
    if a.cikti_json:
        a.cikti_json.parent.mkdir(parents=True, exist_ok=True)
        a.cikti_json.write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 1 if sizinti else 0


if __name__ == "__main__":
    sys.exit(main())
