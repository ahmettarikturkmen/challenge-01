"""Gerçek zamanlı kumaş denetimi demosu ve internetsiz endüstriyel web konsolu (kartta çalışır, OpenCV gerektirir).

Kaynak olarak video dosyası, kamera ya da görüntü klasörü alır. Video dosyası veya görüntü klasörü,
uzaktan erişimli kartta fiziksel kamera bağlanamadığı için "simüle kamera" olarak kullanılır: kareler
belirlenen hızda (gerçek zamanlı) okunur; model yetişemezse video akışında kareler atlanır.

Üç panelli muayene görünümü:
  1. Ham görüntü (renk örtüsüz gerçek kumaş yüzeyi + anormalde 4 px dıştan ince kusur çerçevesi)
  2. Anomali ısı haritası (renkli bindirme + tepe nişangâhı + dikey renk skalası)
  3. Kusur yakın çekim (gerçek çözünürlüklü ham ROI büyüteç) + canlı karar/donanım telemetrisi

Ekransız modda (--web-port 8765 --gosterme) yalnızca Python standart kütüphanesiyle çalışan %100
internetsiz endüstriyel SCADA web konsolu sunar: canlı MJPEG akışı, SVG anomali skoru zaman grafiği,
küçük resimli kusur günlüğü, canlı opaklık/duraklatma kontrolleri ve PLC/SCADA uyumlu /durum + /rapor JSON.

Örnekler:
    sudo -s; source /opt/t3-edgeai-env
    python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu
    python3 src/demo.py --kaynak veri/demo --kare-hizi 0.5 --dongu --web-port 8765 --gosterme
    python3 src/demo.py --kaynak /dev/video2
    python3 src/demo.py --kaynak demo.mp4 --kaydet demo_cikti.mp4 --gosterme
"""

from __future__ import annotations

import argparse
import base64
import collections
import datetime
import http.server
import json
import socketserver
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpio_cikis import GpioAlarmCikisi  # noqa: E402
from imu_kapisi import ImuTitresimKapisi  # noqa: E402
from model import MODEL_DIZINI, GemDenetim, bgr_oku, kare_kirp, kusur_ozeti, tam_boy_harita  # noqa: E402
from sistem import IslemCpuOlcer, en_yuksek_sicaklik, islem_bellegi_mb  # noqa: E402

try:
    import cv2
except ImportError:
    sys.exit("demo.py OpenCV gerektirir (pip install opencv-python==4.10.0.84)")

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp"}
UST = 46          # üst başlık şeridi yüksekliği
ALT_BASLIK = 26   # panel başlık şeridi yüksekliği
PANEL = 380       # ham görüntü ve ısı haritası panellerinin boyutu
ARA = 10          # paneller arası boşluk
SKALA_W = 34      # ısı haritası ile yakın çekim arası (skala dahil)
KENAR = 12        # dış çerçeve boşluğu
ASCII_IPUCU = ("\nOpenCV, Windows'ta Türkçe karakterli (ş, İ, ı …) yollardaki videoları açamaz; dosyayı "
               "C:\\gemdenetim\\ gibi ASCII bir klasöre koyun. (Kartta/Linux'ta bu sorun yoktur.)")


class Kaynak:
    """Video / kamera / klasör kaynağını gerçek zamanlı kare akışına çevirir."""

    def __init__(self, kaynak: str, kare_hizi: float | None, dongu: bool):
        self.dongu = dongu
        yol = Path(kaynak)
        self.klasor = sorted(p for p in yol.glob("*") if p.suffix.lower() in GORUNTU_UZANTILARI) if yol.is_dir() else None
        self.simulasyon = self.klasor is not None or yol.is_file()
        if self.klasor is not None:
            if not self.klasor:
                raise SystemExit(f"{kaynak} içinde görüntü yok")
            self.fps = kare_hizi or 2.0
        else:
            hedef = int(kaynak) if kaynak.isdigit() else kaynak
            self.yakala = cv2.VideoCapture(hedef)
            if not self.yakala.isOpened():
                raise SystemExit(f"kaynak açılamadı: {kaynak}" + ASCII_IPUCU * (not kaynak.isascii()))
            self.fps = kare_hizi or self.yakala.get(cv2.CAP_PROP_FPS) or 30.0
        self.baslangic = time.perf_counter()
        self.okunan = 0
        self.son_ad = ""

    def oku(self) -> np.ndarray | None:
        """Şu anki zamana karşılık gelen kareyi BGR olarak döndürür (geride kalınmışsa kare atlar)."""
        if self.klasor is not None:
            if self.okunan >= len(self.klasor) and not self.dongu:
                return None
            gecikme = self.baslangic + self.okunan / self.fps - time.perf_counter()
            if gecikme > 0:
                time.sleep(gecikme)
            elif gecikme < -1.0 / self.fps:
                self.baslangic = time.perf_counter() - self.okunan / self.fps
            yol = self.klasor[self.okunan % len(self.klasor)]
            self.son_ad = yol.name
            self.okunan += 1
            kare = bgr_oku(yol)
            if kare is None:
                raise SystemExit(f"görüntü okunamadı: {yol}")
            return kare
        hedef_kare = int((time.perf_counter() - self.baslangic) * self.fps)
        if not self.simulasyon:
            tamam, kare = self.yakala.read()
            self.son_ad = f"kamera_{self.okunan:06d}"
            self.okunan += 1
            return kare if tamam else None
        while self.okunan < hedef_kare:
            if not self.yakala.grab():
                return self._basa_sar()
            self.okunan += 1
        while int((time.perf_counter() - self.baslangic) * self.fps) < self.okunan:
            time.sleep(0.002)
        tamam, kare = self.yakala.read()
        self.son_ad = f"kare_{self.okunan:06d}"
        self.okunan += 1
        return kare if tamam else self._basa_sar()

    def _basa_sar(self) -> np.ndarray | None:
        if not self.dongu:
            return None
        self.yakala.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.baslangic, self.okunan = time.perf_counter(), 0
        tamam, kare = self.yakala.read()
        return kare if tamam else None


VARSAYILAN_BASLIK = "GemDenetim | Takim Synapse - T3-GEM-O1 (C7x+MMA)"
VARSAYILAN_ETIKET = "MVTec AD carpet test goruntuleri (egitimde yok)"
_TR = str.maketrans("çğıöşüÇĞİÖŞÜâÂ", "cgiosuCGIOSUaA")


def ascii_yap(metin: str) -> str:
    """OpenCV yazı tipi yalnızca ASCII çizer; Türkçe harfleri en yakın karşılığına çevirir."""
    return metin.translate(_TR).encode("ascii", "replace").decode("ascii")


def yazi(tuval, metin, xy, olcek=0.55, renk=(240, 244, 248), kalinlik=1):
    cv2.putText(tuval, metin, xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalinlik, cv2.LINE_AA)


def yakin_cekim(ham_kare: np.ndarray, ozet: dict | None, boyut: int = 180) -> tuple[np.ndarray | None, float]:
    """Anormal bölgenin yüksek çözünürlüklü ham yakın çekimini (renk örtüsüz ROI büyüteç) üretir."""
    if not ozet or ozet.get("kutu") is None:
        return None, 1.0
    h, w = ham_kare.shape[:2]
    kx0, ky0, kx1, ky1 = ozet["kutu"]
    kenar = float(np.clip(max(kx1 - kx0, ky1 - ky0) * 1.75, 0.22, 0.68))
    yarim = 0.5 * kenar
    cx = float(np.clip(0.5 * (kx0 + kx1), yarim, 1.0 - yarim))
    cy = float(np.clip(0.5 * (ky0 + ky1), yarim, 1.0 - yarim))
    px0, py0 = max(0, int(round((cx - yarim) * w))), max(0, int(round((cy - yarim) * h)))
    px1, py1 = min(w, int(round((cx + yarim) * w))), min(h, int(round((cy + yarim) * h)))
    if px1 - px0 < 8 or py1 - py0 < 8:
        return None, 1.0
    roi = cv2.resize(ham_kare[py0:py1, px0:px1], (boyut, boyut), interpolation=cv2.INTER_CUBIC)
    return roi, 1.0 / max(kenar, 1e-6)


def _skala_ciz(tuval: np.ndarray, x: int, y: int, yukseklik: int) -> None:
    """Isı haritası yanında ince dikey renk skalası; beyaz çizgi karar eşiğidir."""
    grad = np.linspace(255, 0, yukseklik, dtype=np.uint8)[:, None]
    tuval[y:y + yukseklik, x:x + 8] = cv2.applyColorMap(np.repeat(grad, 8, axis=1), cv2.COLORMAP_JET)
    y_esik = y + int(yukseklik * (1.0 - 1.0 / 1.5))
    cv2.line(tuval, (x - 3, y_esik), (x + 10, y_esik), (255, 255, 255), 2)


ZEMIN = (23, 19, 17)
SERIT = (33, 27, 22)
CIZGI = (60, 50, 42)
BASLIK_RENGI = (205, 214, 226)
KIRMIZI = (68, 68, 239)
YESIL = (94, 197, 34)
SARI = (0, 215, 255)


def ciz(kare_bgr, harita, skor, esik, anormal, bilgi: dict, simulasyon: bool, etiket: str = VARSAYILAN_ETIKET,
        baslik: str = VARSAYILAN_BASLIK, ozet: dict | None = None,
        alfa_ust: float = 0.60, kare_adi: str = "", ust_serit: bool = True) -> np.ndarray:
    """Sade üç eşit panel: ham görüntü | ısı haritası | ham yakın çekim.

    Web panelinde başlık, skor ve karar kartları HTML'de olduğu için ust_serit=False ile
    tekrarlanan metinler çizilmez (sıfır çift gösterim, daha düşük CPU ve daha hafif JPEG).
    """
    ust_h = UST if ust_serit else 6
    y_img = ust_h + ALT_BASLIK
    x1 = KENAR
    x2 = x1 + PANEL + ARA
    x3 = x2 + PANEL + SKALA_W
    W = x3 + PANEL + KENAR
    H = y_img + PANEL + KENAR
    tuval = np.full((H, W, 3), ZEMIN, np.uint8)
    durum_renk = KIRMIZI if anormal else YESIL

    if ust_serit:
        cv2.rectangle(tuval, (0, 0), (W, UST), SERIT, -1)
        cv2.line(tuval, (0, UST - 1), (W, UST - 1), CIZGI, 1)
        yazi(tuval, ascii_yap(baslik), (KENAR + 2, 30), 0.62, (245, 248, 252), 1)
        rozet = "ANORMAL" if anormal else "NORMAL"
        (rw, _), _ = cv2.getTextSize(rozet, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        cv2.rectangle(tuval, (W - KENAR - rw - 28, 9), (W - KENAR, 37), durum_renk, -1)
        yazi(tuval, rozet, (W - KENAR - rw - 14, 30), 0.62, (255, 255, 255), 2)
        skor_metin = f"skor {skor:.3f} / esik {esik:.3f}"
        (sw, _), _ = cv2.getTextSize(skor_metin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        yazi(tuval, skor_metin, (W - KENAR - rw - 46 - sw, 29), 0.5, (190, 200, 214), 1)

    # Panel başlıkları
    ham_kare = kare_kirp(kare_bgr)
    roi_img, buyutme = yakin_cekim(ham_kare, ozet, PANEL) if anormal else (None, 1.0)
    yazi(tuval, "HAM GORUNTU", (x1, ust_h + 18), 0.5, BASLIK_RENGI, 1)
    yazi(tuval, "ANOMALI ISI HARITASI", (x2, ust_h + 18), 0.5, BASLIK_RENGI, 1)
    yazi(tuval, f"KUSUR YAKIN CEKIM  {buyutme:.1f}x" if roi_img is not None else "KUSUR YAKIN CEKIM",
         (x3, ust_h + 18), 0.5, BASLIK_RENGI, 1)

    # 1) Ham görüntü
    kare = cv2.resize(ham_kare, (PANEL, PANEL), interpolation=cv2.INTER_AREA)
    tuval[y_img:y_img + PANEL, x1:x1 + PANEL] = kare

    # 2) Isı haritası + ince skala
    buyuk = tam_boy_harita(harita, PANEL)
    oran = np.clip(buyuk / max(esik, 1e-6), 0, 1.5) / 1.5
    renkli = cv2.applyColorMap((oran * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alfa = (np.clip((oran - 0.35) / 0.4, 0, 1) * float(np.clip(alfa_ust, 0.0, 0.90)))[..., None]
    tuval[y_img:y_img + PANEL, x2:x2 + PANEL] = (kare * (1 - alfa) + renkli * alfa).astype(np.uint8)
    _skala_ciz(tuval, x2 + PANEL + 10, y_img, PANEL)

    # Kusur çerçevesi (hasarın kenarını kapatmaması için 4 px dıştan)
    if anormal and ozet and ozet.get("kutu") is not None:
        kx0, ky0, kx1, ky1 = ozet["kutu"]
        lx0, ly0 = max(2, int(kx0 * PANEL) - 4), max(2, int(ky0 * PANEL) - 4)
        lx1, ly1 = min(PANEL - 3, int(kx1 * PANEL) + 4), min(PANEL - 3, int(ky1 * PANEL) + 4)
        for x0 in (x1, x2):
            cv2.rectangle(tuval, (x0 + lx0, y_img + ly0), (x0 + lx1, y_img + ly1), SARI, 2)

    # 3) Ham yakın çekim ya da sade "sağlam" kartı
    if roi_img is not None:
        tuval[y_img:y_img + PANEL, x3:x3 + PANEL] = roi_img
    else:
        cv2.rectangle(tuval, (x3, y_img), (x3 + PANEL - 1, y_img + PANEL - 1), (28, 34, 26), -1)
        metin = "YUZEY SAGLAM"
        (tw, th), _ = cv2.getTextSize(metin, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cx, cy = x3 + PANEL // 2, y_img + PANEL // 2
        cv2.circle(tuval, (cx, cy - 34), 22, YESIL, 2, cv2.LINE_AA)
        cv2.line(tuval, (cx - 10, cy - 34), (cx - 3, cy - 26), YESIL, 3, cv2.LINE_AA)
        cv2.line(tuval, (cx - 3, cy - 26), (cx + 11, cy - 42), YESIL, 3, cv2.LINE_AA)
        yazi(tuval, metin, (cx - tw // 2, cy + 22), 0.9, YESIL, 2)

    for x0 in (x1, x2, x3):
        cv2.rectangle(tuval, (x0, y_img), (x0 + PANEL - 1, y_img + PANEL - 1), durum_renk, 2)
    return tuval


_WEB_HTML = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GemDenetim · Takım Synapse · T3-GEM-O1 Endüstriyel Muayene Konsolu</title>
<style>
:root{
  --bg:#0c0f14;--panel:#141922;--panel2:#1a212d;--line:#263142;
  --text:#eef2f7;--muted:#93a4bc;--ok:#22c55e;--err:#ef4444;--warn:#f59e0b;--accent:#3b82f6;
}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(circle at top,#141b28 0%,var(--bg) 55%);color:var(--text);
  font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:14px 18px 24px}
.kapsa{max-width:1280px;margin:0 auto;display:flex;flex-direction:column;gap:12px}
.ust{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;
  background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:10px 16px}
.marka{display:flex;align-items:center;gap:10px}
.marka h1{margin:0;font-size:18px;letter-spacing:.2px}
.marka small{display:block;font-size:12px;color:var(--muted)}
.rozetler{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.rozet{display:inline-flex;align-items:center;gap:6px;padding:5px 10px;border-radius:999px;
  font-size:12px;font-weight:600;border:1px solid var(--line);background:var(--panel2);color:var(--text)}
.rozet.tidl{border-color:#2563eb;background:#172554;color:#93c5fd}
.rozet.offline{border-color:#15803d;background:#052e16;color:#86efac}
.rozet.sim{border-color:#d97706;background:#451a03;color:#fcd34d}
.nokta{width:8px;height:8px;border-radius:50%;background:var(--ok);display:inline-block}
.yayin-kutu{background:#090b0f;border:2px solid var(--line);border-radius:12px;overflow:hidden;
  transition:border-color .2s,box-shadow .2s}
.yayin-kutu.err{border-color:rgba(239,68,68,.85);box-shadow:0 0 24px rgba(239,68,68,.18)}
.yayin-kutu.ok{border-color:rgba(34,197,94,.55);box-shadow:0 0 18px rgba(34,197,94,.10)}
.yayin-kutu img{width:100%;display:block}
.kpi{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
@media(max-width:960px){.kpi{grid-template-columns:repeat(2,1fr)}}
.kart{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:11px 13px}
.etiket{font-size:11px;text-transform:uppercase;letter-spacing:.6px;color:var(--muted)}
.deger{font-size:21px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}
.alt{font-size:12px;color:var(--muted);margin-top:3px;font-variant-numeric:tabular-nums}
.ok{color:var(--ok)}.err{color:var(--err)}
.cubuk{height:7px;background:#253042;border-radius:999px;margin-top:7px;position:relative;overflow:hidden}
.cubuk-ic{height:100%;width:0%;background:var(--ok);transition:width .2s}
.cubuk-esik{position:absolute;left:50%;top:0;bottom:0;width:2px;background:#fff}
.alt-izgara{display:grid;grid-template-columns:1.35fr 1fr;gap:12px}
@media(max-width:960px){.alt-izgara{grid-template-columns:1fr}}
.kutu{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 14px;display:flex;flex-direction:column;gap:10px}
.kutu-baslik{display:flex;justify-content:space-between;align-items:center;font-size:13px;font-weight:600;color:#d6e0ee}
svg.grafik{width:100%;height:168px;background:#0d1118;border:1px solid var(--line);border-radius:8px;display:block}
.kontroller{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;
  background:var(--panel2);border:1px solid var(--line);border-radius:8px;padding:8px 12px;font-size:12px}
.btn{background:#1e293b;color:var(--text);border:1px solid #334155;border-radius:7px;padding:6px 12px;
  font-size:12px;font-weight:600;cursor:pointer}
.btn:hover{background:#273549}
.btn.aktif{background:#991b1b;border-color:#ef4444}
.btn.birincil{background:#1d4ed8;border-color:#3b82f6}
.kayitlar{display:flex;flex-direction:column;gap:8px;max-height:224px;overflow-y:auto}
.kayit{display:flex;gap:10px;align-items:center;background:var(--panel2);border:1px solid var(--line);
  border-left:3px solid var(--err);border-radius:8px;padding:6px 8px;cursor:pointer}
.kayit:hover{border-color:#475569}
.kayit img{width:58px;height:58px;object-fit:cover;border-radius:6px;border:1px solid #eab308;flex-shrink:0}
.kayit-bilgi{font-size:12px;line-height:1.45;font-variant-numeric:tabular-nums}
.bos{color:var(--muted);font-size:12px;text-align:center;padding:34px 10px}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.78);display:none;align-items:center;justify-content:center;z-index:99;padding:20px}
.modal.acik{display:flex}
.modal-ic{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;max-width:440px;width:100%;text-align:center}
.modal-ic img{width:100%;border-radius:8px;border:2px solid #eab308}
</style>
</head>
<body>
<div class="kapsa">
  <div class="ust">
    <div class="marka">
      <svg width="34" height="34" viewBox="0 0 36 36" fill="none" aria-hidden="true">
        <rect x="2" y="2" width="32" height="32" rx="8" fill="#172554" stroke="#3b82f6" stroke-width="2"/>
        <circle cx="18" cy="18" r="8" stroke="#60a5fa" stroke-width="2.2"/>
        <circle cx="18" cy="18" r="3" fill="#22c55e"/>
        <path d="M18 5V9M18 27V31M5 18H9M27 18H31" stroke="#93c5fd" stroke-width="1.8" stroke-linecap="round"/>
      </svg>
      <div>
        <h1>GemDenetim · Takım Synapse</h1>
        <small>T3 Gemstone O1 (TI AM67A C7x DSP + MMA) · Gerçek Zamanlı Tekstil Yüzey Muayene İstasyonu</small>
      </div>
    </div>
    <div class="rozetler">
      <span class="rozet tidl" id="sag">TIDL INT8</span>
      <span class="rozet offline"><span class="nokta"></span>İNTERNETSİZ</span>
      <span class="rozet sim" id="kaynak_rozet">SİMÜLASYON VERİSİ</span>
    </div>
  </div>

  <div class="yayin-kutu ok" id="yayin_kutu">
    <img id="ana_img" src="" alt="GemDenetim Canlı 3 Panelli Muayene Akışı">
  </div>

  <div class="kpi">
    <div class="kart">
      <div class="etiket">Muayene Kararı</div>
      <div class="deger ok" id="karar">NORMAL</div>
      <div class="alt" id="alan">Kusur alanı: %0.0</div>
    </div>
    <div class="kart">
      <div class="etiket">Anomali Skoru / Eşik</div>
      <div class="deger" id="skor">0.000 / 0.710</div>
      <div class="cubuk"><div class="cubuk-ic" id="skor_bar"></div><div class="cubuk-esik"></div></div>
    </div>
    <div class="kart">
      <div class="etiket">Hızlandırıcı Gecikmesi</div>
      <div class="deger" id="hiz">- ms</div>
      <div class="alt" id="kapasite">Kapasite: - FPS</div>
    </div>
    <div class="kart">
      <div class="etiket">Kart Kaynakları</div>
      <div class="deger" id="donanim">-</div>
      <div class="alt" id="sicaklik">SoC: - °C</div>
    </div>
    <div class="kart">
      <div class="etiket">Üretim Hattı Sayacı</div>
      <div class="deger" id="sayac">0 / 0</div>
      <div class="alt" id="oran">Kusur oranı: %0.0</div>
    </div>
  </div>

  <div class="alt-izgara">
    <div class="kutu">
      <div class="kutu-baslik">
        <span>Canlı Anomali Skoru Zaman Çizelgesi (Son 40 Kare)</span>
        <span style="font-size:11px;color:var(--muted)" id="kare_adi">-</span>
      </div>
      <svg class="grafik" id="grafik" viewBox="0 0 600 168" preserveAspectRatio="none"></svg>
      <div class="kontroller">
        <div style="display:flex;gap:8px;align-items:center">
          <button class="btn" id="btn_duraklat" onclick="duraklatDegistir()">Duraklat</button>
          <a class="btn birincil" href="/rapor" download="gemdenetim_rapor.json" style="text-decoration:none">JSON Rapor İndir</a>
        </div>
        <label style="display:flex;align-items:center;gap:8px;color:var(--muted)">
          Isı Haritası Opaklığı:
          <input type="range" id="alfa_slider" min="0" max="85" value="60" oninput="alfaGonder(this.value)">
          <strong id="alfa_val" style="color:var(--text);min-width:34px">%60</strong>
        </label>
      </div>
    </div>

    <div class="kutu">
      <div class="kutu-baslik">
        <span>Son Tespit Edilen Kusurlar (Ham Yakın Çekim)</span>
        <span style="font-size:11px;color:var(--muted)">İncelemek için tıkla</span>
      </div>
      <div class="kayitlar" id="kayitlar"><div class="bos">Henüz kusur kaydedilmedi — yüzey normal.</div></div>
    </div>
  </div>
</div>

<div class="modal" id="modal" onclick="this.classList.remove('acik')">
  <div class="modal-ic" onclick="event.stopPropagation()">
    <img id="modal_img" src="" alt="Ham Kusur Yakın Çekimi">
    <p id="modal_txt" style="font-size:13px;color:var(--muted);margin:10px 0 12px"></p>
    <button class="btn" onclick="document.getElementById('modal').classList.remove('acik')">Kapat</button>
  </div>
</div>

<script>
let duraklatildi = false;
function grafikCiz(gecmis, esik){
  const svg = document.getElementById('grafik');
  const W = 600, H = 168, padL = 38, padR = 12, padT = 14, padB = 20;
  const maxY = Math.max(esik * 1.8, ...gecmis.map(p => p.skor), 1.0);
  const xMap = i => padL + (gecmis.length <= 1 ? 0 : (i / (gecmis.length - 1)) * (W - padL - padR));
  const yMap = v => H - padB - (Math.min(v, maxY) / maxY) * (H - padT - padB);
  const yE = yMap(esik);
  let h = `<line x1="${padL}" y1="${yE}" x2="${W-padR}" y2="${yE}" stroke="#ef4444" stroke-dasharray="5,4" stroke-width="1.5"/>`
        + `<text x="4" y="${yE+4}" fill="#fca5a5" font-size="10">${esik.toFixed(2)}</text>`
        + `<text x="4" y="${padT+4}" fill="#64748b" font-size="10">${maxY.toFixed(1)}</text>`
        + `<text x="4" y="${H-padB}" fill="#64748b" font-size="10">0.0</text>`;
  if(gecmis.length){
    const pts = gecmis.map((p,i)=>`${xMap(i).toFixed(1)},${yMap(p.skor).toFixed(1)}`).join(' ');
    const area = `${padL},${H-padB} ${pts} ${xMap(gecmis.length-1).toFixed(1)},${H-padB}`;
    h += `<polygon points="${area}" fill="rgba(59,130,246,0.14)"/>`
       + `<polyline points="${pts}" fill="none" stroke="#60a5fa" stroke-width="2.2"/>`;
    gecmis.forEach((p,i)=>{
      const cx = xMap(i).toFixed(1), cy = yMap(p.skor).toFixed(1);
      const col = p.anormal ? '#ef4444' : '#22c55e';
      const r = i === gecmis.length - 1 ? 4.5 : 2.8;
      h += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}"/>`;
    });
  }
  svg.innerHTML = h;
}
function modalAcIdx(idx){
  const g = (window._gunluk || [])[idx];
  if(!g) return;
  document.getElementById('modal_img').src = 'data:image/jpeg;base64,' + g.kucuk_resim;
  document.getElementById('modal_txt').textContent =
    `Kare #${g.kare_no} (${g.kare_adi}) | Saat: ${g.zaman} | Skor: ${g.skor.toFixed(3)} | Alan: %${g.alan_yuzde.toFixed(1)}`;
  document.getElementById('modal').classList.add('acik');
}
async function duraklatDegistir(){
  duraklatildi = !duraklatildi;
  await fetch('/kontrol?duraklat=' + (duraklatildi ? '1' : '0'));
  const b = document.getElementById('btn_duraklat');
  b.textContent = duraklatildi ? 'Devam Et' : 'Duraklat';
  b.classList.toggle('aktif', duraklatildi);
}
async function alfaGonder(v){
  document.getElementById('alfa_val').textContent = '%' + v;
  await fetch('/kontrol?alfa=' + (Number(v)/100).toFixed(2));
}
let sonYayinNo = -1;
let yukleniyor = false;
function ekraniUygula(d, imgSrc){
  if(imgSrc) document.getElementById('ana_img').src = imgSrc;
  const kutu = document.getElementById('yayin_kutu');
  kutu.className = 'yayin-kutu ' + (d.anormal ? 'err' : 'ok');
  const k = document.getElementById('karar');
  k.textContent = d.anormal ? 'ANORMAL' : 'NORMAL';
  k.className = 'deger ' + (d.anormal ? 'err' : 'ok');
  document.getElementById('alan').textContent = 'Kusur alanı: %' + (d.kusur_alan_yuzde || 0).toFixed(1);
  document.getElementById('skor').textContent = d.skor.toFixed(3) + ' / ' + d.esik.toFixed(3);
  const pct = Math.min(100, (d.skor / Math.max(2 * d.esik, 1e-6)) * 100);
  const bar = document.getElementById('skor_bar');
  bar.style.width = pct.toFixed(1) + '%';
  bar.style.background = d.anormal ? '#ef4444' : '#22c55e';
  document.getElementById('hiz').textContent = d.model_ms.toFixed(1) + ' ms';
  document.getElementById('kapasite').textContent = 'Kapasite: ' + d.kapasite_fps.toFixed(1) + ' FPS (toplam ' + d.toplam_ms.toFixed(1) + ' ms)';
  const ramTxt = d.ram_mb != null ? d.ram_mb.toFixed(0) + ' MB' : '-';
  document.getElementById('donanim').textContent = '%' + (d.cpu_yuzde || 0).toFixed(0) + ' · ' + ramTxt;
  document.getElementById('sicaklik').textContent = 'SoC Sıcaklığı: ' + (d.sicaklik_c != null ? d.sicaklik_c.toFixed(1) + ' °C' : '-');
  document.getElementById('sayac').textContent = d.toplam_kare + ' / ' + d.kusurlu_kare;
  document.getElementById('oran').textContent = 'Kusur oranı: %' + d.kusur_orani_yuzde.toFixed(1);
  document.getElementById('sag').textContent = d.saglayici;
  document.getElementById('kare_adi').textContent = d.kare_adi ? ('Örnek: ' + d.kare_adi) : '-';
  const kr = document.getElementById('kaynak_rozet');
  kr.textContent = d.simulasyon ? 'SİMÜLASYON VERİSİ' : 'CANLI KAMERA';
  if(Array.isArray(d.gecmis)) grafikCiz(d.gecmis, d.esik);
  if(Array.isArray(d.kusur_gunlugu) && d.kusur_gunlugu.length){
    window._gunluk = d.kusur_gunlugu;
    const el = document.getElementById('kayitlar');
    el.innerHTML = d.kusur_gunlugu.map((g, idx) => {
      const src = 'data:image/jpeg;base64,' + g.kucuk_resim;
      return `<div class="kayit" onclick="modalAcIdx(${idx})">
        <img src="${src}" alt="Kusur #${g.kare_no}">
        <div class="kayit-bilgi">
          <div><strong style="color:#fca5a5">Kare #${g.kare_no}</strong> · ${g.zaman} · <span style="color:#93a4bc">${g.kare_adi}</span></div>
          <div>Skor: <strong>${g.skor.toFixed(3)}</strong> · Alan: <strong>%${g.alan_yuzde.toFixed(1)}</strong> · Konum: (${g.konum[0].toFixed(2)}, ${g.konum[1].toFixed(2)})</div>
        </div>
      </div>`;
    }).join('');
  }
}
async function guncelle(){
  if(yukleniyor) return;
  yukleniyor = true;
  try{
    const d = await (await fetch('/durum', {cache:'no-store'})).json();
    if(d.yayin_no && d.yayin_no !== sonYayinNo){
      const url = '/kare/' + d.yayin_no + '.jpg';
      await new Promise(resolve => {
        const tmp = new Image();
        tmp.onload = () => { sonYayinNo = d.yayin_no; ekraniUygula(d, url); resolve(); };
        tmp.onerror = () => resolve();
        tmp.src = url;
      });
    }
  }catch(e){}
  yukleniyor = false;
  setTimeout(guncelle, 180);
}
guncelle();
</script>
</body>
</html>""".encode("utf-8")


class WebYayin:
    """Ekransız T3-GEM-O1 için internetsiz MJPEG + SCADA JSON sunucusu (yalnız standart kütüphane)."""

    def __init__(self, host: str, port: int):
        self._kilit = threading.Condition()
        self._jpeg: bytes | None = None
        self._kareler: collections.OrderedDict[int, bytes] = collections.OrderedDict()
        self._kare_no = 0
        self.duraklatildi = False
        self.alfa_ust = 0.60
        self._durum: dict = {
            "anormal": False, "skor": 0.0, "esik": 0.0, "model_ms": 0.0, "toplam_ms": 0.0,
            "kapasite_fps": 0.0, "cpu_yuzde": 0.0, "ram_mb": None, "sicaklik_c": None,
            "toplam_kare": 0, "kusurlu_kare": 0, "kusur_orani_yuzde": 0.0,
            "saglayici": "-", "simulasyon": True, "kare_adi": "",
            "gecmis": [], "kusur_gunlugu": [],
        }
        yayin = self

        class Isleyici(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                parcali = urllib.parse.urlsplit(self.path)
                yol = parcali.path
                if yol in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(_WEB_HTML)
                elif yol == "/durum":
                    with yayin._kilit:
                        govde = json.dumps(yayin._durum, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(govde)
                elif yol == "/rapor":
                    with yayin._kilit:
                        rapor = {k: v for k, v in yayin._durum.items() if k != "kusur_gunlugu"}
                        rapor["kusur_kayitlari"] = [
                            {k: v for k, v in g.items() if k != "kucuk_resim"}
                            for g in yayin._durum.get("kusur_gunlugu", [])
                        ]
                        govde = json.dumps(rapor, ensure_ascii=False, indent=2).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="gemdenetim_rapor.json"')
                    self.end_headers()
                    self.wfile.write(govde)
                elif yol == "/kontrol":
                    qs = urllib.parse.parse_qs(parcali.query)
                    with yayin._kilit:
                        if "duraklat" in qs:
                            yayin.duraklatildi = qs["duraklat"][0] in ("1", "true", "evet")
                        if "alfa" in qs:
                            try:
                                yayin.alfa_ust = float(np.clip(float(qs["alfa"][0]), 0.0, 0.90))
                            except ValueError:
                                pass
                        yanit = {"duraklatildi": yayin.duraklatildi, "alfa_ust": yayin.alfa_ust}
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(json.dumps(yanit).encode("utf-8"))
                elif yol.startswith("/kare/") and yol.endswith(".jpg"):
                    try:
                        istenen = int(yol[6:-4])
                    except ValueError:
                        istenen = -1
                    with yayin._kilit:
                        veri = yayin._kareler.get(istenen) or yayin._jpeg
                    if veri is None:
                        self.send_error(404)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(veri)))
                    self.end_headers()
                    self.wfile.write(veri)
                elif yol == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    son = -1
                    while True:
                        with yayin._kilit:
                            yayin._kilit.wait_for(lambda: yayin._kare_no != son, timeout=2.0)
                            if yayin._jpeg is None or yayin._kare_no == son:
                                continue
                            veri, son = yayin._jpeg, yayin._kare_no
                        try:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + veri + b"\r\n")
                        except OSError:
                            break
                else:
                    self.send_error(404)

        class Sunucu(socketserver.ThreadingMixIn, http.server.HTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._sunucu = Sunucu((host, port), Isleyici)
        self._ip = threading.Thread(target=self._sunucu.serve_forever, daemon=True)
        self._ip.start()

    def guncelle(self, tuval: np.ndarray, durum: dict) -> None:
        ok, buf = cv2.imencode(".jpg", tuval, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            return
        veri = buf.tobytes()
        with self._kilit:
            self._kare_no += 1
            self._jpeg = veri
            self._kareler[self._kare_no] = veri
            while len(self._kareler) > 6:
                self._kareler.popitem(last=False)
            durum_kopya = dict(durum)
            durum_kopya["yayin_no"] = self._kare_no
            self._durum = durum_kopya
            self._kilit.notify_all()

    def kapat(self) -> None:
        self._sunucu.shutdown()
        self._sunucu.server_close()


def _kucuk_resim_b64(ham_kare: np.ndarray, ozet: dict | None) -> str:
    """Web kusur günlüğü için ham yakın çekimin küçük JPEG base64 kopyasını üretir."""
    roi, _ = yakin_cekim(ham_kare, ozet, boyut=144)
    if roi is None:
        return ""
    ok, buf = cv2.imencode(".jpg", roi, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def main() -> int:
    ayristirici = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ayristirici.add_argument("--kaynak", required=True, help="video dosyası, kamera (/dev/videoN ya da sayı) ya da klasör")
    ayristirici.add_argument("--model-dizini", type=Path, default=MODEL_DIZINI)
    ayristirici.add_argument("--mod", choices=("tidl", "cpu"), default="tidl")
    ayristirici.add_argument("--kare-hizi", type=float, help="kaynak kare hızını zorla (klasörde varsayılan 2)")
    ayristirici.add_argument("--yumusatma", type=int,
                             help="karar için son N skorun medyanı (varsayılan: video/kamera 3, klasör 1)")
    ayristirici.add_argument("--etiket", default=VARSAYILAN_ETIKET, help="simülasyon kutusundaki açıklama satırı")
    ayristirici.add_argument("--baslik", default=VARSAYILAN_BASLIK, help="pencerenin üst başlığı")
    ayristirici.add_argument("--dongu", action="store_true", help="kaynak bitince başa sar")
    ayristirici.add_argument("--kaydet", type=Path, help="çıktıyı video olarak kaydet (.mp4)")
    ayristirici.add_argument("--gosterme", action="store_true", help="pencere açma (yalnızca kaydet / web yayını)")
    ayristirici.add_argument("--web-port", type=int, default=0,
                             help="ekransız yerel ağ / SSH port yönlendirme canlı MJPEG + SCADA paneli (ör. 8765)")
    ayristirici.add_argument("--web-host", default="127.0.0.1", help="web paneli dinleme adresi")
    ayristirici.add_argument("--imu", action="store_true",
                             help="kart üstü ICM-20948 SPI IMU titreşim/bulanıklık kapısını etkinleştir")
    ayristirici.add_argument("--gpio-hat", type=int, default=None,
                             help="kusur anında HIGH çekilecek 40-pin GPIO hattı (isteğe bağlı)")
    ayristirici.add_argument("--tam-ekran", action="store_true")
    a = ayristirici.parse_args()

    model = GemDenetim(a.model_dizini, mod=a.mod)
    imu = ImuTitresimKapisi() if a.imu else None
    if imu is not None:
        kal = imu.durgun_kalibre_et(50, 0.01)
        if kal.get("aktif"):
            imu.baslat(100.0)
            print(f"IMU aktif ({kal['chip_id']}, esik={kal['ivme_esik_g']}g)", flush=True)
        else:
            print(f"IMU pasif ({kal.get('hata', 'bulunamadi')})", flush=True)
    gpio = GpioAlarmCikisi(hat=a.gpio_hat) if a.gpio_hat is not None else None
    kaynak = Kaynak(a.kaynak, a.kare_hizi, a.dongu)
    web = WebYayin(a.web_host, a.web_port) if a.web_port > 0 else None
    print(f"Sağlayıcı: {model.saglayici} | kaynak: {a.kaynak} ({kaynak.fps:.1f} FPS) | "
          f"{'SIMÜLASYON' if kaynak.simulasyon else 'CANLI'}"
          + (f" | Web: http://{a.web_host}:{a.web_port}" if web else ""), flush=True)

    pencere = "GemDenetim"
    if not a.gosterme:
        cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)
        if a.tam_ekran:
            cv2.setWindowProperty(pencere, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    yazici = None
    yumusatma = a.yumusatma if a.yumusatma is not None else (1 if kaynak.klasor is not None else 3)
    son_skorlar = collections.deque(maxlen=max(1, yumusatma))
    son_sureler = collections.deque(maxlen=30)
    skor_gecmisi = collections.deque(maxlen=40)
    kusur_gunlugu = collections.deque(maxlen=8)
    cpu = IslemCpuOlcer()
    bilgi = {"fps": None, "model_ms": 0.0, "toplam_ms": 0.0, "cpu": 0.0,
             "ram": islem_bellegi_mb()["rss_mb"], "sicaklik": en_yuksek_sicaklik(),
             "saglayici": model.saglayici}
    onceki, sayac = time.perf_counter(), 0
    toplam_kare, kusurlu_kare = 0, 0
    son_kare_durumu = None
    son_alfa = 0.60

    try:
        while True:
            if web is not None and web.duraklatildi:
                if son_kare_durumu is not None and abs(web.alfa_ust - son_alfa) > 1e-4:
                    sk_kare, sk_harita, sk_skor, sk_anormal, sk_ozet, sk_ad = son_kare_durumu
                    son_alfa = web.alfa_ust
                    tuval = ciz(sk_kare, sk_harita, sk_skor, model.esik, sk_anormal, bilgi, kaynak.simulasyon,
                                a.etiket, a.baslik, ozet=sk_ozet, alfa_ust=son_alfa, kare_adi=sk_ad, ust_serit=False)
                    web.guncelle(tuval, web._durum)
                time.sleep(0.15)
                continue

            kare = kaynak.oku()
            if kare is None:
                break
            skor, harita, sure = model.skorla(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
            toplam_kare += 1
            son_skorlar.append(skor)
            son_sureler.append(sure)
            karar_skoru = float(np.median(son_skorlar))
            imu_bilgi = imu.durum() if imu is not None else {"aktif": False, "titresim_var": False}
            titresim_bastirildi = bool(imu_bilgi.get("titresim_var"))
            anormal = (not titresim_bastirildi) and model.karar(karar_skoru)
            if gpio is not None:
                gpio.ayarla(anormal)
            if anormal:
                kusurlu_kare += 1
            ozet = kusur_ozeti(harita, model.esik)
            skor_gecmisi.append({"kare": toplam_kare, "skor": round(karar_skoru, 4), "anormal": anormal})
            if anormal and web is not None:
                b64 = _kucuk_resim_b64(kare_kirp(kare), ozet)
                if b64:
                    kusur_gunlugu.appendleft({
                        "kare_no": toplam_kare,
                        "kare_adi": kaynak.son_ad,
                        "zaman": datetime.datetime.now().strftime("%H:%M:%S"),
                        "skor": round(karar_skoru, 4),
                        "alan_yuzde": ozet["alan_yuzde"],
                        "konum": list(ozet["tepe_xy"]),
                        "kucuk_resim": b64,
                    })
            sayac += 1
            simdi = time.perf_counter()
            if len(son_sureler) == 1:
                bilgi.update(model_ms=sure["model"], toplam_ms=sure["toplam"])
            if simdi - onceki >= 1.0:
                bilgi.update(fps=sayac / (simdi - onceki), cpu=cpu.yuzde(),
                             ram=islem_bellegi_mb()["rss_mb"], sicaklik=en_yuksek_sicaklik(),
                             model_ms=float(np.mean([s["model"] for s in son_sureler])),
                             toplam_ms=float(np.mean([s["toplam"] for s in son_sureler])))
                cpu.sifirla()
                onceki, sayac = simdi, 0
            alfa_ust = web.alfa_ust if web is not None else 0.60
            son_alfa = alfa_ust
            son_kare_durumu = (kare, harita, karar_skoru, anormal, ozet, kaynak.son_ad)
            tuval = ciz(kare, harita, karar_skoru, model.esik, anormal, bilgi, kaynak.simulasyon,
                        a.etiket, a.baslik, ozet=ozet, alfa_ust=alfa_ust, kare_adi=kaynak.son_ad, ust_serit=(web is None))
            if web is not None:
                web.guncelle(tuval, {
                    "anormal": anormal, "skor": round(karar_skoru, 4), "esik": round(model.esik, 4),
                    "kusur_alan_yuzde": ozet["alan_yuzde"], "kusur_kutu": ozet["kutu"],
                    "kusur_merkez": ozet["tepe_xy"], "model_ms": round(sure["model"], 2),
                    "toplam_ms": round(sure["toplam"], 2), "kapasite_fps": round(1000.0 / max(sure["toplam"], 1e-3), 2),
                    "cpu_yuzde": round(bilgi["cpu"], 1),
                    "ram_mb": round(bilgi["ram"], 1) if bilgi["ram"] is not None else None,
                    "sicaklik_c": round(bilgi["sicaklik"], 1) if bilgi["sicaklik"] is not None else None,
                    "saglayici": model.saglayici, "simulasyon": kaynak.simulasyon,
                    "kare_adi": kaynak.son_ad, "toplam_kare": toplam_kare, "kusurlu_kare": kusurlu_kare,
                    "kusur_orani_yuzde": round(100.0 * kusurlu_kare / max(toplam_kare, 1), 2),
                    "imu": imu_bilgi, "titresim_bastirildi": titresim_bastirildi,
                    "gecmis": list(skor_gecmisi), "kusur_gunlugu": list(kusur_gunlugu),
                })
            if a.kaydet:
                if yazici is None:
                    yazici = cv2.VideoWriter(str(a.kaydet), cv2.VideoWriter_fourcc(*"mp4v"), kaynak.fps,
                                             (tuval.shape[1], tuval.shape[0]))
                    if not yazici.isOpened():
                        raise SystemExit(f"video yazılamadı: {a.kaydet}" + ASCII_IPUCU * (not str(a.kaydet).isascii()))
                yazici.write(tuval)
            if not a.gosterme:
                cv2.imshow(pencere, tuval)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except KeyboardInterrupt:
        pass
    if web is not None:
        web.kapat()
    if imu is not None:
        imu.kapat()
    if gpio is not None:
        gpio.kapat()
    model.kapat()
    if yazici is not None:
        yazici.release()
    if toplam_kare == 0:
        print("UYARI: kaynaktan hiç kare okunamadı", file=sys.stderr)
    else:
        print(f"Bitti: {toplam_kare} kare işlendi")
    if not a.gosterme:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
