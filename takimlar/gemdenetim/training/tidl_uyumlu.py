"""ONNX modelini TIDL'in doğru derleyebileceği eşdeğer biçime çevirir.

Sorun: PDN'nin 4x4 çekirdekli, dolgusuz konvolüsyonları TIDL 11.0'da bellek planlamasını bozuyor
("checkErrorFlag ... gProcModFlagForOTFOddRes", ERR_HIGHER_INSTANCEMEM). Hata tek sayılı çözünürlükler
(253, 123, 61 ...) ve çift boyutlu çekirdeklerle ilgili. Denenen ve işe yaramayanlar:
  * 5x5 + simetrik dolgu + iki eksenli Slice: TIDL_RT tek eksenli Slice'ı destekler, iki tek eksenli
    Slice ile de son katmanda aynı bellek hatası.
  * 5x5 + asimetrik dolgu [1,1,0,0]: derleniyor AMA TIDL dolguyu simetrik uyguluyor (çıktı 58x58 olur,
    56x56 olmalı) — sonuç YANLIŞ. Bu yüzden kullanılmaz.

Çözüm (dolgu yok, tüm çözünürlükler çift, matematiksel olarak birebir aynı):
  * Her Conv(k=4, pad=0) → Conv(k=5, pad=0), ağırlığın SON satır/sütunu 0:
        çıktı[i] = sum_{j<4} w[j] * x[i+j]   (5. dokunuşun ağırlığı 0)
    yani özgün çıktının ilk (W-4) elemanı; eksik kalan son eleman girdiyi büyüterek geri kazanılır.
  * Girdi 256 → 260 (sağ/alt kenara 4 sıfır piksel; model.py ve derle_tidl.py ekler). Çözünürlükler:
        260 → 256 → 128 → 124 → 62 → 60 → 56   (özgün: 256 → 253 → 126 → 123 → 61 → 59 → 56)
    Özgün boyuttan küçük her indeksteki değer yalnızca özgün girdi piksellerinden hesaplanır (fazla
    pikseller yalnızca sıfır ağırlıklı dokunuşa ya da atılan kenar indekslerine düşer), bu yüzden
    56x56 çıktı birebir aynıdır. Hesap ~25/16 kat artar ama tamamı hızlandırıcıda kalır.

Kullanım:
    python training/tidl_uyumlu.py --dogrula     # model/gemdenetim_s.onnx → model/gemdenetim_s_tidl.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
GIRIS_EK = 4  # 256 + 4 = 260


def girdiyi_genislet(tensor: np.ndarray, hedef: int) -> np.ndarray:
    """(1, 3, H, W) tensörü sağ/alt kenara sıfır ekleyerek (1, 3, hedef, hedef) yapar."""
    ek_h, ek_w = hedef - tensor.shape[2], hedef - tensor.shape[3]
    if ek_h == 0 and ek_w == 0:
        return tensor
    return np.pad(tensor, ((0, 0), (0, 0), (0, ek_h), (0, ek_w)), mode="constant")


def birlesik_farki_ayir(model: onnx.ModelProto) -> int:
    """Concat(öğretmen, öğrenci) → Conv  ⇒  Conv(öğretmen) + Conv(öğrenci)   (birebir aynı).

    Birleşik "fark" konvolüsyonunda öğretmen ağırlıkları (normalizasyon katlanmış, |w| ≤ 5.5) öğrenci
    ağırlıklarından ~12 kat büyük; TIDL tek ölçekle nicemleyince öğrenci kısmı kayboluyor ve harita
    sistematik olarak büyüyor (PC emülasyonunda 16-bit'te bile korelasyon 0.45). Ayrık konvolüsyonlarda
    her biri kendi ölçeğini alır; derleme quantization_scale_type=4 (kanal başına) ile yapılır.
    """
    uretici = {o: d for d in model.graph.node for o in d.output}
    baslaticilar = {b.name: b for b in model.graph.initializer}
    sayac = 0
    for dugum in list(model.graph.node):
        if dugum.op_type != "Conv" or dugum.input[0] not in uretici:
            continue
        birlestir = uretici[dugum.input[0]]
        eksen = {a.name: helper.get_attribute_value(a) for a in birlestir.attribute}.get("axis")
        if birlestir.op_type != "Concat" or eksen != 1 or len(birlestir.input) != 2:
            continue
        kullanan = [d for d in model.graph.node if birlestir.output[0] in d.input]
        if len(kullanan) != 1:
            continue
        w = numpy_helper.to_array(baslaticilar[dugum.input[1]])
        b = numpy_helper.to_array(baslaticilar[dugum.input[2]]) if len(dugum.input) > 2 else np.zeros(w.shape[0], w.dtype)
        kanallar = [_kanal_sayisi(model, x) for x in birlestir.input]
        assert sum(kanallar) == w.shape[1], (kanallar, w.shape)
        nitelikler = {a.name: helper.get_attribute_value(a) for a in dugum.attribute}
        ad = dugum.name or dugum.output[0]
        parcalar, bas = [], 0
        for i, (giris, k) in enumerate(zip(birlestir.input, kanallar)):
            wi = numpy_helper.from_array(np.ascontiguousarray(w[:, bas:bas + k]), f"{ad}_w{i}")
            bi = numpy_helper.from_array(b if i == 0 else np.zeros_like(b), f"{ad}_b{i}")
            model.graph.initializer.extend([wi, bi])
            cikis = f"{ad}_parca{i}"
            parcalar.append(helper.make_node("Conv", [giris, wi.name, bi.name], [cikis], name=f"{ad}_parca{i}",
                                             **nitelikler))
            bas += k
        topla = helper.make_node("Add", [p.output[0] for p in parcalar], list(dugum.output), name=f"{ad}_topla")
        sira = list(model.graph.node).index(dugum)
        yeni = [d for d in model.graph.node if d is not dugum and d is not birlestir]
        sira = sum(1 for d in list(model.graph.node)[:sira] if d is not birlestir)
        yeni[sira:sira] = parcalar + [topla]
        del model.graph.node[:]
        model.graph.node.extend(yeni)
        for ad_ in [dugum.input[1]] + ([dugum.input[2]] if len(dugum.input) > 2 else []):
            if not any(ad_ in d.input for d in model.graph.node):
                model.graph.initializer.remove(baslaticilar[ad_])
        sayac += 1
    return sayac


def _kanal_sayisi(model: onnx.ModelProto, tensor: str) -> int:
    cikarim = onnx.shape_inference.infer_shapes(model)
    for v in list(cikarim.graph.value_info) + list(cikarim.graph.input):
        if v.name == tensor:
            return v.type.tensor_type.shape.dim[1].dim_value
    raise KeyError(tensor)


def oz_carpimi_ayir(model: onnx.ModelProto) -> int:
    """Mul(x, x) ⇒ iki ayrı girişli Mul(x, x_kopya) (birebir aynı, sıfır ek parametre).

    edgeai-tidl-tools 11_00_06_00 içe aktarıcısındaki topolojik sıralama (tidl_onnxRtImport_EP.cpp),
    iki girişi aynı tensör olan Mul(x, x) düğümünde çöküyor ("Could not open sort onnx graph in
    topological order").

    İlk denemede kullanılan AveragePool(1×1, stride=1) doğruluk açısından eşdeğer olsa da gerçek
    AM67A C7x donanımında katman profiliyle ölçüldüğünde 227,2 ms (toplam 294,4 ms sürenin %77,2'si)
    tükettiği görüldü. Üretici düğüm Add(a, b) ise bunu vektörize C7x çekirdeğinde yalnızca 0,18 ms
    süren eşdeğer Add(b, a) kopyasıyla ayırmak aynı çıktıyı ~4,4× hızlanmayla verir.
    """
    uretici = {o: d for d in model.graph.node for o in d.output}
    sayac = 0
    for dugum in list(model.graph.node):
        if dugum.op_type != "Mul" or len(dugum.input) != 2 or dugum.input[0] != dugum.input[1]:
            continue
        x = dugum.input[0]
        kopya = f"{x}_kopya"
        ad = dugum.name or dugum.output[0]
        kaynak = uretici.get(x)
        if kaynak is not None and kaynak.op_type == "Add" and len(kaynak.input) == 2:
            ek = helper.make_node("Add", [kaynak.input[1], kaynak.input[0]], [kopya], name=f"{ad}_kopya_add")
        else:
            ek = helper.make_node("AveragePool", [x], [kopya], name=f"{ad}_kopya_ap1x1",
                                  kernel_shape=[1, 1], strides=[1, 1])
        dugum.input[1] = kopya
        sira = list(model.graph.node).index(dugum)
        model.graph.node.insert(sira, ek)
        sayac += 1
    return sayac


def havuzlari_dwconv_yap(model: onnx.ModelProto) -> int:
    """AveragePool(2×2, stride=2) ⇒ sabit 0.25 ağırlıklı depthwise Conv(2×2, stride=2, group=C).

    Matematiksel olarak birebir eşdeğerdir; C7x+MMA üzerinde AveragePool veri taşıma yükünün
    depthwise konvolüsyonla düşüp düşmediğini ölçmek için ablasyon dönüşümüdür.
    """
    sayac = 0
    for i, dugum in enumerate(list(model.graph.node)):
        if dugum.op_type != "AveragePool":
            continue
        nitelik = {a.name: helper.get_attribute_value(a) for a in dugum.attribute}
        if list(nitelik.get("kernel_shape", [])) != [2, 2] or list(nitelik.get("strides", [])) != [2, 2]:
            continue
        c = _kanal_sayisi(model, dugum.input[0])
        ad = dugum.name or f"dw_havuz_{sayac}"
        w = np.full((c, 1, 2, 2), 0.25, dtype=np.float32)
        b = np.zeros((c,), dtype=np.float32)
        wi = numpy_helper.from_array(w, f"{ad}_dw_w")
        bi = numpy_helper.from_array(b, f"{ad}_dw_b")
        model.graph.initializer.extend([wi, bi])
        yeni = helper.make_node(
            "Conv", [dugum.input[0], wi.name, bi.name], list(dugum.output),
            name=f"{ad}_dwconv", kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0], group=c,
        )
        idx = list(model.graph.node).index(dugum)
        model.graph.node.remove(dugum)
        model.graph.node.insert(idx, yeni)
        sayac += 1
    return sayac


def girisi_uint8_yap(model: onnx.ModelProto) -> int:
    """Grafik girişini uint8 yapıp başa Cast(FLOAT) düğümü ekler (A53 float kopyasını kaldırır)."""
    giris = model.graph.input[0]
    eski_ad = giris.name
    float_ad = f"{eski_ad}_f32"
    giris.type.tensor_type.elem_type = onnx.TensorProto.UINT8
    for dugum in model.graph.node:
        for i, inp in enumerate(dugum.input):
            if inp == eski_ad:
                dugum.input[i] = float_ad
    cast_dugum = helper.make_node("Cast", [eski_ad], [float_ad], name="giris_u8_cast", to=onnx.TensorProto.FLOAT)
    model.graph.node.insert(0, cast_dugum)
    return 1


def donustur(model: onnx.ModelProto, havuz_dwconv: bool = False, uint8_giris: bool = False) -> tuple[onnx.ModelProto, int]:
    baslaticilar = {b.name: b for b in model.graph.initializer}
    sayac = 0
    for dugum in model.graph.node:
        nitelik = {a.name: helper.get_attribute_value(a) for a in dugum.attribute}
        if not (dugum.op_type == "Conv" and list(nitelik.get("kernel_shape", [])) == [4, 4]):
            continue
        assert list(nitelik.get("pads", [0, 0, 0, 0])) == [0, 0, 0, 0], dugum.name
        assert list(nitelik.get("strides", [1, 1])) == [1, 1] and nitelik.get("group", 1) == 1, dugum.name
        agirlik = numpy_helper.to_array(baslaticilar[dugum.input[1]])
        w5 = np.zeros(agirlik.shape[:2] + (5, 5), dtype=agirlik.dtype)
        w5[:, :, :4, :4] = agirlik
        baslaticilar[dugum.input[1]].CopyFrom(numpy_helper.from_array(w5, dugum.input[1]))
        for a in dugum.attribute:
            if a.name == "kernel_shape":
                a.ints[:] = [5, 5]
        sayac += 1
    boyutlar = model.graph.input[0].type.tensor_type.shape.dim
    for d in boyutlar[2:]:
        d.dim_value = d.dim_value + GIRIS_EK
    del model.graph.value_info[:]
    sayac += birlesik_farki_ayir(model)
    sayac += oz_carpimi_ayir(model)
    if havuz_dwconv:
        del model.graph.value_info[:]
        sayac += havuzlari_dwconv_yap(model)
    if uint8_giris:
        del model.graph.value_info[:]
        sayac += girisi_uint8_yap(model)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model, sayac


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--girdi", type=Path, default=TAKIM_DIZINI / "model" / "gemdenetim_s.onnx")
    p.add_argument("--cikti", type=Path, default=TAKIM_DIZINI / "model" / "gemdenetim_s_tidl.onnx")
    p.add_argument("--dogrula", action="store_true")
    p.add_argument("--havuz-dwconv", action="store_true",
                   help="AveragePool 2x2 dugumlerini sabit 0.25 depthwise Conv 2x2'ye cevir")
    p.add_argument("--uint8", action="store_true",
                   help="Girdiyi uint8 + dahili Cast(FLOAT) yap (A53 float32 donusumunu kaldirir)")
    a = p.parse_args()

    model, sayac = donustur(onnx.load(str(a.girdi)), havuz_dwconv=a.havuz_dwconv, uint8_giris=a.uint8)
    onnx.save(model, str(a.cikti))
    giris = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    cikis = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
    print(f"{sayac} dönüşüm (4x4→5x5 konvolüsyonlar + birleşik fark ayırma); girdi {giris}, çıktı {cikis} → {a.cikti} "
          f"({a.cikti.stat().st_size / 2**20:.1f} MB)")

    if a.dogrula:
        import onnxruntime as ort
        ozgun, yeni = (ort.InferenceSession(str(y), providers=["CPUExecutionProvider"]) for y in (a.girdi, a.cikti))
        g0, g1 = ozgun.get_inputs()[0], yeni.get_inputs()[0]
        rng = np.random.default_rng(0)
        en_buyuk = 0.0
        for _ in range(3):
            x = rng.uniform(-2.2, 2.7, size=g0.shape).astype(np.float32)
            y0 = ozgun.run(None, {g0.name: x})[0]
            # fazla piksellere rastgele değer koy: çıktıyı etkilememeli
            xg = girdiyi_genislet(x, g1.shape[2])
            xg[:, :, g0.shape[2]:, :] = rng.uniform(-3, 3, size=xg[:, :, g0.shape[2]:, :].shape)
            xg[:, :, :, g0.shape[3]:] = rng.uniform(-3, 3, size=xg[:, :, :, g0.shape[3]:].shape)
            y1 = yeni.run(None, {g1.name: xg})[0]
            assert y0.shape == y1.shape, (y0.shape, y1.shape)
            en_buyuk = max(en_buyuk, float(np.max(np.abs(y0 - y1)) / (np.max(np.abs(y0)) + 1e-12)))
        print(f"Doğrulama: çıktı biçimi {y0.shape}, en büyük göreli fark {en_buyuk:.2e}")
        if en_buyuk > 1e-4:
            raise SystemExit("Dönüştürülmüş model farklı sonuç veriyor!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
