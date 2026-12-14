import os
import threading
import time
from collections import deque
from pathlib import Path

_cpu: tuple[int, int] | None = None
_last: tuple[float, dict] | None = None


def _cpu_busy() -> float | None:
    global _cpu
    try:
        fields = [int(v) for v in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    except (OSError, ValueError):
        return None
    idle, total = fields[3] + fields[4], sum(fields)
    last, _cpu = _cpu, (idle, total)
    if last is None or total == last[1]:
        return None
    return round(100 * (1 - (idle - last[0]) / (total - last[1])), 1)


def gpus() -> list[dict]:
    """Return memory, busy share and edge temperature of each GPU with amdgpu sysfs counters."""
    cards = []
    for total in sorted({p.resolve() for p in Path("/sys/class/drm").glob("*/device/mem_info_vram_total")}):
        dev = total.parent
        try:
            card = dict(total=int(total.read_text()), used=int((dev / "mem_info_vram_used").read_text()))
            busy = dev / "gpu_busy_percent"
            card["busy"] = int(busy.read_text()) if busy.exists() else None
            temp = next(dev.glob("hwmon/hwmon*/temp1_input"), None)
            card["temp"] = int(temp.read_text()) / 1000 if temp else None
            cards.append(card)
        except (OSError, ValueError):
            continue
    return cards


class History:
    """Samples of use, memory share and temperature of the largest GPU, taken from the first read on."""

    def __init__(self, period: float = 2.0, keep: int = 1800):
        self.period, self.samples, self.thread = period, deque(maxlen=keep), None

    def _loop(self) -> None:
        while cards := gpus():
            card = max(cards, key=lambda c: c["total"])
            self.samples.append([round(time.time(), 1), card["busy"], round(100 * card["used"] / card["total"], 1), card["temp"]])
            time.sleep(self.period)

    def read(self) -> dict:
        """Return the samples as [time, busy %, memory %, °C] and whether a GPU was found."""
        if self.thread is None:
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        return dict(samples=list(self.samples), found=bool(self.samples) or self.thread.is_alive())


history = History()


def stats() -> dict:
    """Return load, CPU use, memory and GPU counters of this machine, sampled at most twice per second."""
    global _last
    if _last and time.monotonic() - _last[0] < 0.5:
        return _last[1]
    info = dict(load=os.getloadavg()[0], cpus=os.cpu_count(), cpu=_cpu_busy(), memory=None, gpus=gpus())
    try:
        mem = {k: int(v.split()[0]) * 1024 for k, _, v in (line.partition(":") for line in Path("/proc/meminfo").read_text().splitlines())}
        info["memory"] = dict(used=mem["MemTotal"] - mem["MemAvailable"], total=mem["MemTotal"])
    except (OSError, KeyError, ValueError):
        pass
    _last = (time.monotonic(), info)
    return info
