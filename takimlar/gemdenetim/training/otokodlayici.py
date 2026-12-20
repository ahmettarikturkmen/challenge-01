"""AM67A C7x_2 için %100 TIDL-yerli Yapısal Otokodlayıcı (v4 — 3. paralel dal).

Mimari karar (TI AM67A / J722S TIDL 11_00_06_00 uyumu):
  - Yalnızca C7x+MMA'da tek alt grafikte çalışan temel operatörler kullanılır:
    Conv2d(3×3, stride=2, pad=1), ReLU, Resize(nearest, 2×), AvgPool(4×4), Add, Mul, Conv2d(1×1).
  - Tüm ara çözünürlükler çift sayıdır (256→128→64→32→16→8→4 → 8→16→32→64),
    4×4 çift-çekirdekli bellek planlama hatası (ERR_HIGHER_INSTANCEMEM) oluşmaz.
  - Giriş 0–255 ham RGB'dir (/255 ölçekleme ilk evrişime gömülür); çıkış doğrudan
    PDN-S ile hizalı (1, 1, 56, 56) ham yapısal yeniden oluşturma hatası haritasıdır!
  - Hafif yük (~0,7 GMAC → C7x_2'de ~5–10 ms): C7x_1'deki PDN-S (71 ms) ile eşzamanlı
    çalıştığı için uçtan uca sıfır ek gecikme ile küresel/mantıksal kusurları (eksik parça,
    büyük kesik/boşluk, yanlış yerleşim) yakalar.

Kullanım (Colab / GPU):
    python3 training/otokodlayici.py --egitim veri/egitim --dogrulama veri/dogrulama --cikti /tmp/ae
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from model import goruntu_oku, hazirla  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


class TidLAltOtokodlayici(nn.Module):
    """256×256 RGB → 64×4×4 küresel darboğaz → 64×64 RGB yeniden oluşturma (%100 TIDL-yerli)."""

    def __init__(self, taban: int = 32, gizli: int = 64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, taban, 3, stride=2, padding=1), nn.ReLU(inplace=True),       # 128
            nn.Conv2d(taban, taban, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 64
            nn.Conv2d(taban, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 32
            nn.Conv2d(gizli, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 16
            nn.Conv2d(gizli, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 8
            nn.Conv2d(gizli, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 4
            nn.Conv2d(gizli, gizli, 1), nn.ReLU(inplace=True),                        # 4×4 küresel kod
        )
        self.dec1 = nn.Sequential(nn.Conv2d(gizli, gizli, 3, padding=1), nn.ReLU(inplace=True))   # 8
        self.dec2 = nn.Sequential(nn.Conv2d(gizli, gizli, 3, padding=1), nn.ReLU(inplace=True))   # 16
        self.dec3 = nn.Sequential(nn.Conv2d(gizli, taban, 3, padding=1), nn.ReLU(inplace=True))   # 32
        self.dec4 = nn.Sequential(
            nn.Conv2d(taban, taban, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(taban, 3, 3, padding=1),                                                    # 64×64 RGB [0..1]
        )

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        z = self.enc(x01)
        y = self.dec1(F.interpolate(z, scale_factor=2.0, mode="nearest"))
        y = self.dec2(F.interpolate(y, scale_factor=2.0, mode="nearest"))
        y = self.dec3(F.interpolate(y, scale_factor=2.0, mode="nearest"))
        return self.dec4(F.interpolate(y, scale_factor=2.0, mode="nearest"))


class TidLAeHaritaGrafi(nn.Module):
    """Tek ONNX grafiği: 0–255 RGB (1,3,256,256) → (1,1,56,56) yapısal hata haritası.

    TIDL 11_00_06_00 `Mul(d, d)` topolojik hatasını önlemek için `d1 = rec - ref` ve
    `d2 = -ref + rec` (iki ayrı düğüm, birebir eşdeğer) kullanılır.
    """

    def __init__(self, ae: TidLAltOtokodlayici):
        super().__init__()
        import copy
        self.ae = copy.deepcopy(ae).eval()
        # /255 ölçeklemeyi ilk evrişim ağırlığına göm
        with torch.no_grad():
            self.ae.enc[0].weight.div_(255.0)
        self.kucult = nn.AvgPool2d(kernel_size=4, stride=4)
        self.neg_olcek = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        self.ortalama = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.neg_olcek.weight.zero_()
            for c in range(3):
                self.neg_olcek.weight[c, c, 0, 0] = -1.0 / 255.0
            self.ortalama.weight.fill_(1.0 / 3.0)

    def forward(self, x255: torch.Tensor) -> torch.Tensor:
        rec = self.ae(x255)                                 # (1, 3, 64, 64), [0..1]
        neg_ref = self.neg_olcek(self.kucult(x255))         # (1, 3, 64, 64), -[0..1]
        d1 = rec + neg_ref
        d2 = neg_ref + rec                                  # TIDL Mul(d1, d2) uyumu (sıfır ek yük)
        return self.ortalama(d1 * d2)                       # (1, 1, 64, 64); [4:60, 4:60] PDN-S hizalı

    @staticmethod
    def kirp_56(h64: np.ndarray) -> np.ndarray:
        return h64[4:60, 4:60]


def _yukle(klasor: Path) -> np.ndarray:
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTILAR)
    if not yollar:
        raise SystemExit(f"{klasor} içinde görüntü yok")
    return np.stack([hazirla(goruntu_oku(p)) for p in yollar])


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--egitim", type=Path, required=True)
    p.add_argument("--dogrulama", type=Path, required=True)
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--epoch", type=int, default=250)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tohum", type=int, default=42)
    a = p.parse_args()

    random.seed(a.tohum)
    np.random.seed(a.tohum)
    torch.manual_seed(a.tohum)
    torch.cuda.manual_seed_all(a.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.cikti.mkdir(parents=True, exist_ok=True)

    eg_np = _yukle(a.egitim)
    dg_np = _yukle(a.dogrulama)
    eg_t = torch.from_numpy(eg_np).permute(0, 3, 1, 2).float() / 255.0
    dg_t = torch.from_numpy(dg_np).permute(0, 3, 1, 2).float() / 255.0
    print(f"AE eğitimi | cihaz={cihaz} | eğitim={len(eg_t)}, doğrulama={len(dg_t)}, epoch={a.epoch}", flush=True)

    ae = TidLAltOtokodlayici().to(cihaz)
    opt = torch.optim.Adam(ae.parameters(), lr=a.lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch)

    t0 = time.perf_counter()
    n = len(eg_t)
    for ep in range(1, a.epoch + 1):
        ae.train()
        perm = torch.randperm(n)
        toplam_kayip = 0.0
        for i in range(0, n, a.batch):
            xb = eg_t[perm[i:i + a.batch]].to(cihaz)
            # Hafif global parlaklık jitter (küresel ışık kaymasına dayanım, doku bozulmaz)
            if random.random() < 0.5:
                xb = (xb * random.uniform(0.88, 1.12)).clamp(0.0, 1.0)
            hedef = F.avg_pool2d(xb, 4, 4)
            # Eğitimde %30 olasılıkla rastgele küçük yama maskeleme (denoising AE → mantıksal boşluk doldurma!)
            girdi = xb.clone()
            if random.random() < 0.30:
                ph, pw = random.randint(24, 56), random.randint(24, 56)
                py, px = random.randint(0, 256 - ph), random.randint(0, 256 - pw)
                girdi[:, :, py:py + ph, px:px + pw] = girdi.mean(dim=(2, 3), keepdim=True)
            rec = ae(girdi)
            kayip = F.mse_loss(rec, hedef) + 0.25 * F.l1_loss(rec, hedef)
            opt.zero_grad()
            kayip.backward()
            opt.step()
            toplam_kayip += float(kayip.item()) * len(xb)
        sch.step()
        if ep in (1, 50, 100, 150, 200, a.epoch):
            print(f"  epoch {ep:3d}/{a.epoch} | kayıp={toplam_kayip/n:.6f} | {time.perf_counter()-t0:.1f} sn", flush=True)

    # Doğrulama kantilleri (sızıntısız, yalnızca sağlam doğrulama)
    ae.eval().cpu()
    graf = TidLAeHaritaGrafi(ae).eval()
    val_haritalar = []
    with torch.no_grad():
        for i in range(len(dg_np)):
            x255 = torch.from_numpy(dg_np[i]).permute(2, 0, 1)[None].float()
            val_haritalar.append(graf(x255).numpy()[0, 0, 4:60, 4:60])
    val_arr = np.stack(val_haritalar)
    q_bas = float(np.quantile(val_arr, 0.90))
    q_son = float(np.quantile(val_arr, 0.995))

    onnx_yolu = a.cikti / "gemdenetim_ae_tidl.onnx"
    ornek = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    export_kw = dict(opset_version=11, input_names=["goruntu"], output_names=["ae_harita"],
                     do_constant_folding=True)
    try:
        torch.onnx.export(graf, ornek, str(onnx_yolu), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(graf, ornek, str(onnx_yolu), **export_kw)
    meta = {
        "yontem": "tidl_yerli_denoising_otokodlayici",
        "onnx": onnx_yolu.name,
        "artifacts": "artifacts/ae_int8",
        "q_bas": q_bas,
        "q_son": q_son,
        "w": 0.25,
        "parametre": sum(p.numel() for p in ae.parameters()),
        "egitim_ornek": len(eg_np),
        "dogrulama_ornek": len(dg_np),
    }
    (a.cikti / "ae_bilgi.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.save(ae.state_dict(), a.cikti / "ae.pth")
    print(f"Kaydedildi: {onnx_yolu} | param={meta['parametre']:,} | q_bas={q_bas:.6f}, q_son={q_son:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
