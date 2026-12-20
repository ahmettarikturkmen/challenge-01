"""T3 Gemstone O1 40-pin GPIO endüstriyel alarm / hat-durdurma (PLC/LED/röle) çıkışı.

Donanım yoksa veya `--gpio-hat` verilmediyse sessizce pasif çalışır; gerçek hatta kusur
doğrulandığında (ve IMU titreşim kapısı aktif değilse) ilgili GPIO hattını HIGH (1) çeker.
"""

from __future__ import annotations

import shutil
import subprocess


class GpioAlarmCikisi:
    """libgpiod (`gpioset`) tabanlı güvenli GPIO alarm arayüzü."""

    def __init__(self, chip: str = "gpiochip0", hat: int | None = None):
        self.chip = chip
        self.hat = hat
        self.aktif = False
        self.son_durum = False
        self._gpioset = shutil.which("gpioset")
        if hat is not None and self._gpioset:
            self.aktif = True

    def ayarla(self, alarm: bool) -> bool:
        """Alarm durumunu (True=HIGH, False=LOW) GPIO hattına yazar."""
        if not self.aktif or self.hat is None:
            self.son_durum = bool(alarm)
            return False
        if bool(alarm) == self.son_durum:
            return True
        deger = "1" if alarm else "0"
        try:
            subprocess.run(
                [self._gpioset, self.chip, f"{self.hat}={deger}"],
                check=False, timeout=0.5, capture_output=True,
            )
            self.son_durum = bool(alarm)
            return True
        except Exception:  # noqa: BLE001
            return False

    def kapat(self) -> None:
        if self.aktif and self.son_durum:
            self.ayarla(False)
