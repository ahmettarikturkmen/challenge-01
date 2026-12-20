"""T3 Gemstone O1 yerleşik ICM-20948 (SPI) IMU titreşim ve hareket bulanıklığı kapısı.

Donanım bağlantısı (T3-GEM-O1 / TI AM67A):
  - Sensör : TDK InvenSense ICM-20948 (9-eksen MEMS IMU)
  - Veriyolu: /dev/spidev0.3 (SPI Mode 3, 1 MHz)
  - Kimlik  : Bank 0, WHO_AM_I (0x00) == 0xEA

Üretim hattında kamera veya konveyör ani darbe/titreşime uğradığında oluşan hareket bulanıklığı
yanlış alarmlara yol açabilir (dayanım testimizde bulanik_3x3 FPR artışı). Bu modül arka planda
100 Hz hızında 3 eksenli ivme ve jiroskop okuyarak yerçekiminden bağımsız pencere-içi RMS
titreşimi hesaplar; durgun taban kalibrasyonunu aşan sarsıntıda `titresim_var=True` bayrağı
üretir. `/dev/spidev0.3` yoksa (PC/CI ortamı) hata vermeden pasif moda geçer.
"""

from __future__ import annotations

import struct
import threading
import time
from collections import deque

import numpy as np

try:
    import spidev  # type: ignore[import-not-found]
except ImportError:
    spidev = None

ICM20948_WHO_AM_I_REG = 0x00
ICM20948_WHO_AM_I_VAL = 0xEA
ICM20948_USER_CTRL = 0x03
ICM20948_PWR_MGMT_1 = 0x06
ICM20948_ACCEL_XOUT_H = 0x2D
ICM20948_REG_BANK_SEL = 0x7F

IVME_OLCEK_2G = 16384.0     # LSB / g (±2g varsayılan)
JIRO_OLCEK_250 = 131.0      # LSB / (°/s) (±250 °/s varsayılan)


class ImuTitresimKapisi:
    """Kart üstü ICM-20948 IMU'dan gerçek zamanlı titreşim/hareket bulanıklığı tespiti."""

    def __init__(self, bus: int = 0, dev: int = 3, hiz_hz: int = 1_000_000,
                 pencere: int = 20, ivme_esik_g: float = 0.045, jiro_esik_dps: float = 6.0):
        self.bus = bus
        self.dev = dev
        self.hiz_hz = hiz_hz
        self.pencere = max(5, pencere)
        self.ivme_esik_g = float(ivme_esik_g)
        self.jiro_esik_dps = float(jiro_esik_dps)

        self.spi = None
        self.aktif = False
        self.chip_id: int | None = None
        self.hata: str = ""
        self._kilit = threading.Lock()
        self._ivmeler: deque[tuple[float, float, float]] = deque(maxlen=self.pencere)
        self._jirolar: deque[tuple[float, float, float]] = deque(maxlen=self.pencere)
        self._okuma_sayisi = 0
        self._baslangic_t = 0.0
        self._dur = threading.Event()
        self._is_parcacigi: threading.Thread | None = None

    def _yaz(self, reg: int, val: int) -> None:
        self.spi.xfer2([reg & 0x7F, val & 0xFF])

    def _oku(self, reg: int, n: int = 1) -> list[int]:
        return self.spi.xfer2([reg | 0x80] + [0x00] * n)[1:]

    def baglan(self) -> bool:
        """ICM-20948 SPI bağlantısını açar, WHO_AM_I (0xEA) doğrular ve ölçümü başlatır."""
        if spidev is None:
            self.hata = "spidev paketi kurulu değil"
            return False
        try:
            spi = spidev.SpiDev()
            spi.open(self.bus, self.dev)
            spi.max_speed_hz = self.hiz_hz
            spi.mode = 3
            self.spi = spi

            # Bank 0 seç, kimlik oku
            self._yaz(ICM20948_REG_BANK_SEL, 0x00)
            who = self._oku(ICM20948_WHO_AM_I_REG, 1)[0]
            self.chip_id = who
            if who != ICM20948_WHO_AM_I_VAL:
                self.hata = f"Beklenmeyen ICM-20948 kimliği: 0x{who:02X} (beklenen 0xEA)"
                self.kapat()
                return False

            # Uykudan çıkar (auto-clock) + SPI-only (I2C arayüzünü kapat)
            self._yaz(ICM20948_PWR_MGMT_1, 0x01)
            time.sleep(0.02)
            self._yaz(ICM20948_USER_CTRL, 0x10)
            time.sleep(0.01)

            self.aktif = True
            self._baslangic_t = time.perf_counter()
            return True
        except Exception as exc:  # noqa: BLE001
            self.hata = str(exc)
            self.kapat()
            return False

    def tek_oku(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """Tek örnek (ivme_g [ax,ay,az], jiro_dps [gx,gy,gz]) okur."""
        ham = bytes(self._oku(ICM20948_ACCEL_XOUT_H, 12))
        ax, ay, az, gx, gy, gz = struct.unpack(">hhhhhh", ham)
        return (
            (ax / IVME_OLCEK_2G, ay / IVME_OLCEK_2G, az / IVME_OLCEK_2G),
            (gx / JIRO_OLCEK_250, gy / JIRO_OLCEK_250, gz / JIRO_OLCEK_250),
        )

    def baslat(self, ornekleme_hz: float = 100.0) -> bool:
        """Arka plan 100 Hz okuma iş parçacığını başlatır."""
        if not self.aktif and not self.baglan():
            return False
        if self._is_parcacigi is not None and self._is_parcacigi.is_alive():
            return True
        periyot = 1.0 / max(ornekleme_hz, 10.0)
        self._dur.clear()
        self._baslangic_t = time.perf_counter()

        def dongu() -> None:
            while not self._dur.is_set():
                t0 = time.perf_counter()
                try:
                    iv, jr = self.tek_oku()
                    with self._kilit:
                        self._ivmeler.append(iv)
                        self._jirolar.append(jr)
                        self._okuma_sayisi += 1
                except Exception as exc:  # noqa: BLE001
                    self.hata = str(exc)
                kalan = periyot - (time.perf_counter() - t0)
                if kalan > 0:
                    time.sleep(kalan)

        self._is_parcacigi = threading.Thread(target=dongu, name="imu-kapisi", daemon=True)
        self._is_parcacigi.start()
        return True

    def durgun_kalibre_et(self, ornek_sayisi: int = 100, aralik_sn: float = 0.01) -> dict:
        """Durgun kartta gerçek taban gürültüsünü ölçüp titreşim eşiklerini otomatik ayarlar."""
        if not self.aktif and not self.baglan():
            return {"aktif": False, "hata": self.hata}
        iv_list, jr_list = [], []
        t0 = time.perf_counter()
        for _ in range(ornek_sayisi):
            iv, jr = self.tek_oku()
            iv_list.append(iv)
            jr_list.append(jr)
            time.sleep(aralik_sn)
        gecen = max(time.perf_counter() - t0, 1e-6)
        iv_arr = np.asarray(iv_list, dtype=np.float64)
        jr_arr = np.asarray(jr_list, dtype=np.float64)
        iv_rms = float(np.sqrt(np.mean(np.sum((iv_arr - iv_arr.mean(axis=0)) ** 2, axis=1))))
        jr_rms = float(np.sqrt(np.mean(np.sum((jr_arr - jr_arr.mean(axis=0)) ** 2, axis=1))))
        yercekimi_g = float(np.linalg.norm(iv_arr.mean(axis=0)))
        self.ivme_esik_g = max(0.035, iv_rms * 6.0)
        self.jiro_esik_dps = max(4.0, jr_rms * 6.0)
        return {
            "aktif": True,
            "chip_id": f"0x{self.chip_id:02X}" if self.chip_id is not None else None,
            "ornek_sayisi": ornek_sayisi,
            "efektif_hz": round(ornek_sayisi / gecen, 1),
            "yercekimi_norm_g": round(yercekimi_g, 4),
            "durgun_ivme_rms_g": round(iv_rms, 5),
            "durgun_jiro_rms_dps": round(jr_rms, 4),
            "ivme_esik_g": round(self.ivme_esik_g, 5),
            "jiro_esik_dps": round(self.jiro_esik_dps, 4),
        }

    def durum(self) -> dict:
        """Anlık pencere RMS değerlerini ve hareket bulanıklığı kapısı kararını döndürür."""
        if not self.aktif:
            return {"aktif": False, "titresim_var": False, "hata": self.hata}
        with self._kilit:
            iv_list = list(self._ivmeler)
            jr_list = list(self._jirolar)
            n = self._okuma_sayisi
        if len(iv_list) < 3:
            return {"aktif": True, "chip_id": f"0x{self.chip_id:02X}", "titresim_var": False, "okuma": n}
        iv_arr = np.asarray(iv_list, dtype=np.float32)
        jr_arr = np.asarray(jr_list, dtype=np.float32)
        iv_rms = float(np.sqrt(np.mean(np.sum((iv_arr - iv_arr.mean(axis=0)) ** 2, axis=1))))
        jr_rms = float(np.sqrt(np.mean(np.sum((jr_arr - jr_arr.mean(axis=0)) ** 2, axis=1))))
        titresim = (iv_rms > self.ivme_esik_g) or (jr_rms > self.jiro_esik_dps)
        gecen = max(time.perf_counter() - self._baslangic_t, 1e-6)
        return {
            "aktif": True,
            "chip_id": f"0x{self.chip_id:02X}",
            "ivme_rms_g": round(iv_rms, 5),
            "jiro_rms_dps": round(jr_rms, 3),
            "ivme_esik_g": round(self.ivme_esik_g, 5),
            "jiro_esik_dps": round(self.jiro_esik_dps, 3),
            "titresim_var": titresim,
            "ornekleme_hz": round(n / gecen, 1),
        }

    def kapat(self) -> None:
        self._dur.set()
        if self._is_parcacigi is not None:
            self._is_parcacigi.join(timeout=0.3)
            self._is_parcacigi = None
        if self.spi is not None:
            try:
                self.spi.close()
            except Exception:  # noqa: BLE001
                pass
            self.spi = None
        self.aktif = False
