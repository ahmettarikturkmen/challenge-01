"""Kart kaynak ölçümleri: CPU, RAM, sıcaklık ve kart bilgisi.

Yalnızca Python standart kütüphanesi ve Linux /proc, /sys dosyaları kullanılır (ek paket gerekmez).
Linux dışında (ör. Windows'ta geliştirme) ölçülemeyen değerler None döner.
"""

from __future__ import annotations

import os
import platform
import time
from pathlib import Path


def _oku(yol: str) -> str | None:
    try:
        return Path(yol).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


# --------------------------------------------------------------------------- bellek

def islem_bellegi_mb() -> dict:
    """Bu işlemin bellek kullanımı: rss (şu an), tepe (en yüksek), MB cinsinden."""
    durum = _oku("/proc/self/status")
    sonuc = {"rss_mb": None, "tepe_mb": None}
    if durum:
        for satir in durum.splitlines():
            if satir.startswith("VmRSS:"):
                sonuc["rss_mb"] = int(satir.split()[1]) / 1024
            elif satir.startswith("VmHWM:"):
                sonuc["tepe_mb"] = int(satir.split()[1]) / 1024
    return sonuc


def sistem_bellegi_mb() -> dict:
    """Toplam ve kullanılabilir sistem belleği (MB)."""
    bilgi = _oku("/proc/meminfo")
    sonuc = {"toplam_mb": None, "kullanilabilir_mb": None}
    if bilgi:
        for satir in bilgi.splitlines():
            if satir.startswith("MemTotal:"):
                sonuc["toplam_mb"] = int(satir.split()[1]) / 1024
            elif satir.startswith("MemAvailable:"):
                sonuc["kullanilabilir_mb"] = int(satir.split()[1]) / 1024
    return sonuc


# --------------------------------------------------------------------------- CPU

class IslemCpuOlcer:
    """Bu işlemin CPU kullanımı (%): 100 = bir çekirdeğin tamamı, en çok 100 × çekirdek sayısı.

    time.process_time() işlemin tüm iş parçacıklarının CPU süresini verir. Hızlandırıcıda (C7x/MMA)
    geçen süre buna dahil değildir; bu yüzden TIDL'de düşük, yalnız CPU modunda yüksek çıkması beklenir.
    """

    def __init__(self):
        self.sifirla()

    def sifirla(self) -> None:
        self._cpu0, self._duvar0 = time.process_time(), time.perf_counter()

    def yuzde(self) -> float:
        duvar = time.perf_counter() - self._duvar0
        return 100.0 * (time.process_time() - self._cpu0) / duvar if duvar > 0 else 0.0


def _cekirdek_sayaclari() -> dict[str, tuple[int, int]] | None:
    stat = _oku("/proc/stat")
    if not stat:
        return None
    sayaclar = {}
    for satir in stat.splitlines():
        if satir.startswith("cpu"):
            ad, *degerler = satir.split()
            degerler = [int(d) for d in degerler]
            bos = degerler[3] + (degerler[4] if len(degerler) > 4 else 0)  # idle + iowait
            sayaclar[ad] = (bos, sum(degerler))
    return sayaclar


class SistemCpuOlcer:
    """Tüm sistemin çekirdek başına CPU kullanımı (%), iki /proc/stat örneği arasındaki farktan."""

    def __init__(self):
        self._onceki = _cekirdek_sayaclari()

    def olc(self) -> dict[str, float] | None:
        simdi = _cekirdek_sayaclari()
        if not simdi or not self._onceki:
            return None
        sonuc = {}
        for ad, (bos, toplam) in simdi.items():
            bos0, toplam0 = self._onceki.get(ad, (bos, toplam))
            fark = toplam - toplam0
            sonuc[ad] = 100.0 * (1 - (bos - bos0) / fark) if fark > 0 else 0.0
        self._onceki = simdi
        return sonuc


# --------------------------------------------------------------------------- sıcaklık

def sicakliklar() -> dict[str, float]:
    """/sys/class/thermal altındaki tüm sıcaklık bölgeleri (°C)."""
    sonuc = {}
    for bolge in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        tur = (_oku(str(bolge / "type")) or bolge.name).strip()
        deger = _oku(str(bolge / "temp"))
        if deger and deger.strip().lstrip("-").isdigit():
            sonuc[f"{bolge.name}:{tur}"] = int(deger) / 1000.0
    return sonuc


def en_yuksek_sicaklik() -> float | None:
    degerler = list(sicakliklar().values())
    return max(degerler) if degerler else None


def ortam_sensoru_hdc2010() -> dict | None:
    """Kart üzeri TI HDC2010 (I2C-3 @ 0x41, Linux IIO) ortam sıcaklığı ve bağıl nem okuması.

    Endüstriyel hatlarda pano içi aşırı ısınma veya yoğuşma kaynaklı lens buğulanmasını
    izlemek için ek kütüphane gerektirmeden /sys/bus/iio altından okur.
    """
    for cihaz in sorted(Path("/sys/bus/iio/devices").glob("iio:device*")):
        ad = (_oku(str(cihaz / "name")) or "").strip().lower()
        if "hdc2010" not in ad:
            continue
        try:
            t_raw = float((_oku(str(cihaz / "in_temp_raw")) or "").strip())
            t_off = float((_oku(str(cihaz / "in_temp_offset")) or "0").strip())
            t_scl = float((_oku(str(cihaz / "in_temp_scale")) or "1").strip())
            h_raw = float((_oku(str(cihaz / "in_humidityrelative_raw")) or "").strip())
            h_scl = float((_oku(str(cihaz / "in_humidityrelative_scale")) or "1").strip())
            return {
                "sensor": ad,
                "cihaz": cihaz.name,
                "ortam_sicaklik_c": round((t_raw + t_off) * t_scl / 1000.0, 2),
                "bagil_nem_yuzde": round(h_raw * h_scl / 1000.0, 2),
            }
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- kart bilgisi

def kart_bilgisi() -> dict:
    """Ölçümün hangi donanım ve yazılımda yapıldığını kaydetmek için."""
    model = _oku("/proc/device-tree/model")
    surum = _oku("/etc/os-release") or ""
    isletim = next((s.split("=", 1)[1].strip('"') for s in surum.splitlines() if s.startswith("PRETTY_NAME=")), None)
    bilgi = {
        "kart": model.strip("\x00\n ") if model else None,
        "isletim_sistemi": isletim or platform.platform(),
        "mimari": platform.machine(),
        "cekirdek_sayisi": os.cpu_count(),
        "python": platform.python_version(),
    }
    try:
        import onnxruntime as ort
        bilgi["onnxruntime"] = ort.__version__
        bilgi["saglayicilar"] = ort.get_available_providers()
    except ImportError:
        pass
    for degisken in ("SOC", "TIDL_TOOLS_PATH", "EDGEAI_SDK_VERSION", "EDGEAI_VERSION"):
        if os.environ.get(degisken):
            bilgi[degisken.lower()] = os.environ[degisken]
    return bilgi
