"""ONNX modelini TI edgeai-tidl-tools ile AM67A (T3-GEM-O1) hızlandırıcısı için derler.

x86 Ubuntu 22.04 / Python 3.10'da (Windows'ta WSL2) çalışır; kartta derleme yapılamaz.
Araç sürümü kartın SDK'sıyla aynı olmalıdır: t3-gem-o1-edgeai 11.0 → edgeai-tidl-tools 11_00_08_00
(gerekirse 11_00_06_00). Kurulum (bir kez) ve her yeni terminalde ortam:
    bash training/tidl_kurulum.sh
    source ~/tidl-ortam.sh

Derleme, kalibrasyon görüntüleriyle INT8 aralıklarını belirler. Kalibrasyon yalnızca EĞİTİM
görüntüleriyle yapılır (test setine dokunulmaz); --sentetik-oran kadarına yapay kusur eklenir ki
kusurlu görüntülerdeki büyük farklar INT8 aralığında doymasın.

Örnekler:
    python3 training/tidl_uyumlu.py --dogrula           # bir kez: 4x4 konvolüsyonları TIDL uyumlu yap
    python3 training/derle_tidl.py --ad int8 --kalibrasyon veri/egitim
    python3 training/derle_tidl.py --ad karma16 --kalibrasyon veri/egitim --karma16-son-dugum 3
    python3 training/derle_tidl.py --ad int8 --kalibrasyon veri/egitim --dogrula test-seti   # PC'de TIDL emülasyonu
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import goruntu_oku, hazirla, tensore_cevir  # noqa: E402
from sentetik import sentetik_kusur  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def kalibrasyon_girdileri(klasor: Path, sayi: int, sentetik_oran: float, tohum: int) -> list[np.ndarray]:
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTILAR)
    if not yollar:
        raise SystemExit(f"{klasor} içinde kalibrasyon görüntüsü yok")
    rng = np.random.default_rng(tohum)
    secilen = rng.choice(len(yollar), size=min(sayi, len(yollar)), replace=False)
    girdiler = []
    for i, indeks in enumerate(secilen):
        rgb = hazirla(goruntu_oku(yollar[indeks]))
        if i < int(round(sentetik_oran * len(secilen))):
            rgb = sentetik_kusur(rgb, rng)
        girdiler.append(tensore_cevir(rgb))
    return girdiler


def son_dugum_ciktilari(onnx_yolu: Path, n: int) -> list[str]:
    import onnx
    dugumler = onnx.load(str(onnx_yolu)).graph.node  # ONNX düğümleri topolojik sıradadır
    return [cikti for d in dugumler[-n:] for cikti in d.output]


def hizlandirici_raporu(onnx_yolu: Path, artifacts: Path) -> dict:
    """Kaç düğümün TIDL'e (C7x/MMA) gittiğini, hangilerinin CPU'da kaldığını çıkarır."""
    import onnx
    dugumler = onnx.load(str(onnx_yolu)).graph.node
    tum = [d.name or d.output[0] for d in dugumler]
    izinli_yolu = artifacts / "allowedNode.txt"
    rapor = {"onnx_dugum": len(tum), "alt_grafik_dosyalari": sorted(p.name for p in artifacts.glob("*tidl_net*"))}
    if izinli_yolu.is_file():
        # Biçim: alt grafik sayısı, sonra her alt grafik için düğüm sayısı ve ONNX düğüm sıra numaraları
        sayilar = [int(s) for s in izinli_yolu.read_text(errors="replace").split()]
        izinli, i = set(), 1
        for _ in range(sayilar[0] if sayilar else 0):
            n = sayilar[i]
            izinli.update(sayilar[i + 1:i + 1 + n])
            i += 1 + n
        cpu_dugumleri = [ad for j, ad in enumerate(tum) if j not in izinli]
        rapor.update(tidl_dugum=len(tum) - len(cpu_dugumleri), cpu_dugum=len(cpu_dugumleri),
                     cpu_dugumleri=cpu_dugumleri)
    else:
        rapor["not"] = "allowedNode.txt bulunamadı; derleme günlüğünden kontrol edin"
    return rapor


def derle(onnx_yolu: str, secenekler: dict, girdiler: list) -> None:
    """Alt süreçte çalışır: TIDLCompilationProvider ile oturum açar, kalibrasyon karelerini geçirir."""
    import onnxruntime as ort
    oturum_secenekleri = ort.SessionOptions()
    oturum_secenekleri.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    oturum = ort.InferenceSession(onnx_yolu, providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                  provider_options=[secenekler, {}], sess_options=oturum_secenekleri)
    giris = oturum.get_inputs()[0]
    hedef_boyut = giris.shape[2]  # TIDL modeli 260 bekler (tidl_uyumlu.py)
    u8_mi = giris.type == "tensor(uint8)"
    for g in girdiler:  # kalibrasyon: derleyici her karede aktivasyon aralıklarını toplar
        g = np.pad(g, ((0, 0), (0, 0), (0, hedef_boyut - g.shape[2]), (0, hedef_boyut - g.shape[3])))
        if u8_mi:
            g = np.clip(g, 0, 255).astype(np.uint8)
        oturum.run(None, {giris.name: g})
    del oturum  # artifacts oturum kapanınca yazılır


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", type=Path, default=TAKIM_DIZINI / "model" / "gemdenetim_s_tidl.onnx",
                   help="TIDL uyumlu model (training/tidl_uyumlu.py üretir)")
    p.add_argument("--ad", default="int8", help="model/artifacts/<ad> klasörüne yazılır")
    p.add_argument("--kalibrasyon", type=Path, required=True, help="kalibrasyon görüntüleri (eğitim seti)")
    p.add_argument("--kare", type=int, default=6, help="advanced_options:calibration_frames")
    p.add_argument("--dogruluk", type=int, choices=(0, 1), default=0,
                   help="accuracy_level: 0 = tek geçiş min/maks kalibrasyonu; 1 = yinelemeli yanlılık kalibrasyonu "
                        "(i7-11800H'de PC emülasyonu kare başına ~3 dk sürer)")
    p.add_argument("--iterasyon", type=int, default=1,
                   help="advanced_options:calibration_iterations. TIDL varsayılanı 50'dir ve accuracy_level 0'da da "
                        "uygulanır; her iterasyon tüm kalibrasyon karelerini emülatörden geçirir")
    p.add_argument("--bit", type=int, choices=(8, 16), default=8, help="tensor_bits")
    p.add_argument("--karma16-son-dugum", type=int, default=0,
                   help="son N düğümün çıktılarını 16-bit yap (output_feature_16bit_names_list)")
    p.add_argument("--inference-mode", type=int, default=0, choices=(0, 1, 2),
                   help="TIDL çok çekirdekli çalışma modu: 0=tek çekirdek, 1=yüksek verim (High Throughput), "
                        "2=düşük gecikme (Low Latency)")
    p.add_argument("--num-cores", type=int, default=1, choices=(1, 2),
                   help="AM67A C7x+MMA çekirdek sayısı (1 veya 2)")
    p.add_argument("--sentetik-oran", type=float, default=0.25)
    p.add_argument("--deny-list", default="", help="CPU'da kalacak operatör türleri, ör. 'Mul,Conv'")
    p.add_argument("--olcek-turu", type=int, default=4, choices=(0, 1, 4),
                   help="advanced_options:quantization_scale_type: 0 tensör başına (2'nin kuvveti olmayan), "
                        "1 2'nin kuvveti, 4 asimetrik kanal başına (TI'ın AM67A için önerisi; fark katmanı için gerekli)")
    p.add_argument("--veri-donusumu", type=int, default=3, help="advanced_options:add_data_convert_ops [Doğrula]")
    p.add_argument("--debug", type=int, default=1,
                   help="debug_level; 0 ile TIDL 11.0 içe aktarıcısı kapanışta segfault verebiliyor")
    p.add_argument("--dogrula", type=Path, help="derlemeden sonra bu test setinde TIDL emülasyonuyla AUROC ölç")
    p.add_argument("--dogrula-sayi", type=int, default=0,
                   help="doğrulamayı sınıf başına eşit, rastgele N görüntüyle sınırla (0 = tümü; emülasyon ~30 sn/kare)")
    p.add_argument("--tohum", type=int, default=0)
    a = p.parse_args()

    if not a.onnx.is_file():
        raise SystemExit(f"{a.onnx} yok; önce: python training/tidl_uyumlu.py --dogrula")
    araclar = os.environ.get("TIDL_TOOLS_PATH")
    if not araclar or not Path(araclar).is_dir():
        raise SystemExit("TIDL_TOOLS_PATH tanımlı değil (edgeai-tidl-tools setup.sh, docstring'e bakın)")
    import onnxruntime as ort
    if "TIDLCompilationProvider" not in ort.get_available_providers():
        raise SystemExit(f"Bu onnxruntime TI sürümü değil (sağlayıcılar: {ort.get_available_providers()})")

    hedef = a.onnx.parent / "artifacts" / a.ad
    # TIDL araçları boşluk ya da ASCII dışı karakter içeren yolları açamaz ("Could Not Open Files"
    # ve ardından segfault). Derleme ASCII bir geçici klasörde yapılır, sonra hedefe kopyalanır.
    # WSL'de /tmp, WSL her yeniden başladığında silinir; ev dizini ASCII ise orası kullanılır.
    ev = Path.home()
    taban = ev / "tidl_calisma" if str(ev).isascii() and " " not in str(ev) else Path(tempfile.gettempdir())
    taban.mkdir(parents=True, exist_ok=True)
    calisma = Path(tempfile.mkdtemp(prefix=f"gemdenetim_tidl_{a.ad}_", dir=taban))
    onnx_yolu = calisma / a.onnx.name
    shutil.copy2(a.onnx, onnx_yolu)
    for ad in ("normalizasyon.json", "gemdenetim_s.onnx"):  # --dogrula için CPU modeli ve ayarlar
        if (a.onnx.parent / ad).is_file() and not (calisma / ad).exists():
            shutil.copy2(a.onnx.parent / ad, calisma / ad)
    artifacts = calisma / "artifacts"
    artifacts.mkdir()  # TIDL boş klasör ister

    secenekler = {
        "tidl_tools_path": araclar,
        "artifacts_folder": str(artifacts),
        "tensor_bits": a.bit,
        "accuracy_level": a.dogruluk,
        "debug_level": a.debug,
        "advanced_options:calibration_frames": a.kare,
        "advanced_options:add_data_convert_ops": a.veri_donusumu,
        "advanced_options:quantization_scale_type": a.olcek_turu,
    }
    secenekler["advanced_options:calibration_iterations"] = a.iterasyon
    if a.inference_mode > 0 or a.num_cores > 1:
        secenekler["advanced_options:inference_mode"] = a.inference_mode
        secenekler["advanced_options:num_cores"] = a.num_cores
        print(f"Çok çekirdekli TIDL modu: inference_mode={a.inference_mode}, num_cores={a.num_cores}")
    if a.deny_list:
        secenekler["deny_list"] = a.deny_list
    if a.karma16_son_dugum:
        adlar = son_dugum_ciktilari(a.onnx, a.karma16_son_dugum)
        secenekler["advanced_options:output_feature_16bit_names_list"] = ",".join(adlar)
        print(f"16-bit çıktılar: {adlar}")

    girdiler = kalibrasyon_girdileri(a.kalibrasyon, a.kare, a.sentetik_oran, a.tohum)
    print(f"Derleniyor: {a.onnx.name} → {artifacts} ({len(girdiler)} kalibrasyon karesi, {a.bit}-bit)", flush=True)
    t0 = time.time()
    # Derleme ayrı süreçte: TIDL içe aktarıcısı derlemeyi bitirdikten sonra kapanışta çökebiliyor; o zaman
    # bile ana süreç çıktıları denetleyip devam eder.
    cocuk = mp.get_context("spawn").Process(target=derle, args=(str(onnx_yolu), secenekler, girdiler))
    cocuk.start()
    cocuk.join()
    sure = time.time() - t0
    if cocuk.exitcode != 0:
        print(f"UYARI: derleme süreci {cocuk.exitcode} koduyla bitti (TIDL kapanış hatası olabilir); "
              f"çıktılar denetleniyor", flush=True)
    eksik = [d for d in ("allowedNode.txt", "onnxrtMetaData.txt") if not (artifacts / d).is_file()]
    agler = list(artifacts.glob("subgraph_*_tidl_net.bin"))
    if eksik or not agler or any(f.stat().st_size == 0 for f in agler) or \
            len(list(artifacts.glob("subgraph_*_tidl_io_*.bin"))) < len(agler):
        raise SystemExit(f"Derleme çıktıları eksik ({artifacts}): eksik={eksik}, ağ={[f.name for f in agler]}")

    shutil.rmtree(artifacts / "tempDir", ignore_errors=True)  # ara dosyalar; çalıştırmada gerekmez
    rapor = hizlandirici_raporu(onnx_yolu, artifacts)
    rapor.update({"ad": a.ad, "tensor_bits": a.bit, "karma16_son_dugum": a.karma16_son_dugum,
                  "kalibrasyon_kare": len(girdiler), "sentetik_oran": a.sentetik_oran,
                  "derleme_sn": round(sure, 1), "secenekler": {k: v for k, v in secenekler.items()
                                                               if k not in ("tidl_tools_path", "artifacts_folder")}})
    if not rapor["alt_grafik_dosyalari"]:
        raise SystemExit(f"Derleme çıktısı oluşmadı ({artifacts}); --debug 2 ile günlüğe bakın")
    shutil.rmtree(hedef, ignore_errors=True)
    shutil.copytree(artifacts, hedef)
    (hedef.parent / f"{a.ad}_hizlandirici_raporu.json").write_text(
        json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    boyut = sum(f.stat().st_size for f in hedef.rglob("*") if f.is_file()) / 2**20
    print(f"Tamam ({sure:.0f} sn, {boyut:.1f} MB) → {hedef}. TIDL düğüm: {rapor.get('tidl_dugum', '?')}/"
          f"{rapor['onnx_dugum']}; CPU'da kalan: {rapor.get('cpu_dugumleri', '?')}")

    if a.dogrula:  # PC'de TIDL emülasyonu: INT8 doğruluk kaybını karta gitmeden ölç (ASCII kopyadan)
        from degerlendir import degerlendir, metrikleri_hesapla, test_setini_oku
        from model import GemDenetim
        ornekler = test_setini_oku(a.dogrula)
        if a.dogrula_sayi:
            rng = np.random.default_rng(a.tohum)
            secilen = []
            for etiket in (0, 1):
                grup = [o for o in ornekler if o[1] == etiket]
                yarim = min(len(grup), a.dogrula_sayi // 2)
                secilen += [grup[i] for i in sorted(rng.choice(len(grup), size=yarim, replace=False))]
            ornekler = secilen
        print(f"Doğrulama: {len(ornekler)} görüntü ({sum(o[1] for o in ornekler)} kusurlu)")
        dogrulama = {"test_seti": str(a.dogrula.name), "goruntu": len(ornekler),
                     "dosyalar": [o[0].name for o in ornekler], "sonuclar": {}}
        for mod in ("cpu", "tidl"):
            model = GemDenetim(calisma, mod=mod, artifacts=artifacts)
            olcum = degerlendir(model, ornekler, isinma=1)
            sonuc = metrikleri_hesapla(model, olcum)
            ek = sonuc["ek_metrikler"]
            dogrulama["sonuclar"][mod] = {"saglayici": model.saglayici, "auroc": sonuc["metrik_degeri"],
                                          "ek_metrikler": ek, "skorlar": [round(float(x), 5) for x in olcum["skorlar"]]}
            print(f"  {mod:4s} ({model.saglayici}): AUROC {sonuc['metrik_degeri']:.4f} · F1 {ek['f1']:.3f} · "
                  f"{json.dumps(ek, ensure_ascii=False)}")
        c, t = (np.asarray(dogrulama["sonuclar"][m]["skorlar"]) for m in ("cpu", "tidl"))
        dogrulama["skor_farki"] = {"ortalama_mutlak": round(float(np.mean(np.abs(c - t))), 5),
                                   "en_buyuk_mutlak": round(float(np.max(np.abs(c - t))), 5),
                                   "korelasyon": round(float(np.corrcoef(c, t)[0, 1]), 5)}
        print(f"  CPU-TIDL skor farkı: {dogrulama['skor_farki']}")
        (hedef.parent / f"{a.ad}_emulasyon_dogrulama.json").write_text(
            json.dumps(dogrulama, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(calisma, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
