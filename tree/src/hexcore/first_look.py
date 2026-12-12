"""The start-time maps, drawn the moment the forecast writes its first history frame.

THE BREAKAGE THIS PREVENTS: the global and variable-resolution doors rendered their maps only after the whole forecast
(`forecast --no-products`, then `products`), so the first map of a 24 h run waited for all 24 hours to integrate.
On 2026-10-23 the 60 km globe wrote its f000 frame 20 s into the forecast stage and
the f000 maps take 13 s to draw (71 pictures, all views); the run's first map still came only after the forecast
and the full products pass.

The forecast door lists each finished frame in ``history-ready.jsonl`` (its path, step and time, written after the
frame's durable sidecar), or, on an executor that keeps no such list, writes the sidecar itself (the variable-
resolution door's: 2026-10-23 its first look waited for a list that never came). FirstLook waits for the first, then draws that one frame with the products door in
a CPU-only process of its own, into the same tree and case the full products stage writes (same file names, so the
full pass replaces them with identical pictures). The cards are never touched; a forecast that ends without a frame
ends the wait. Nothing here can fail the run: a failed first look is reported, and the full pass draws every frame.

Then every later hour, the same way. THE BREAKAGE THIS PREVENTS (a hex global 60 km 24 h
run on gpuwm-hex 0.4.4, 2026-10-24): the first look rendered f000 only, so f000 reached the site 62.5 s into the
forecast, then nothing for 3 min, then f001-f024 together after the forecast and the full pass; a 10-day run would hold
every hour after f000 for the whole forecast. After f000 the thread follows the same list and draws each frame the
forecast closes the moment it is closed, one frame per draw and several draws at once (as many as the host's memory
and cores carry, ``live_slots``), so the drawing keeps level with a forecast on many cards; when the forecast ends
(``finish``) the frames it closed last are drawn the same way before the full pass begins. These draws run at low CPU
priority, carry no point soundings, and draw no windowed map (those need the whole series): the full pass draws those.
Each draw has its own scratch, so draws never share one; the files several draws share in the tree (a view's
georeference and receipts, the case's manifest and index) are written whole and merged under a lock (render_door).
The thread records what it rendered in ``live-frames.json`` beside the forecast folder, which also tells a host (the WOOF
worker) that the door draws every hour itself.

The receipt also lets the full pass skip what is already drawn (``products --live-frames``). THE BREAKAGE THIS
PREVENTS (hex global 60 km 24 h, 2026-10-24): with every hour drawn live, the full pass still redrew all 25
frames' maps after the forecast (81 s), so the run's "done" came no sooner. The receipt names each frame drawn with
exit 0 (its size and mtime, so a frame the forecast rewrote is drawn again), the tree and case it went into, and the
products the draws made; the full pass then draws only the whole-run maps (windowed products), the frames no live
draw took, and the point soundings.

An ensemble runs one first look per member (``global_ensemble``). THE BREAKAGE THIS PREVENTS (a hex
global-120km ensemble, 2 members, GFS 2026-10-24 00Z, 6 h): the ensemble door ran no first look, so
no member's map existed until the forecast and every member's full products pass had ended, and all 610 maps reached
the site at the end. Members of one resident group share a forecast parent folder, so each member's look names its own
``receipt`` and ``log``; a ``gate`` shared by the members' looks bounds how many live draws run at once on the host.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

READY = "history-ready.jsonl"
DURABLE = "*history.*.nc.durable.json"
LIVE_RECEIPT = "live-frames.json"
#: The CPU priority (nice) the live draws after the first run at: the forecast is on the card.
LIVE_NICE = int(os.environ.get("GPUWM_HEX_LIVE_FRAMES_NICE", "10"))
#: GPUWM_HEX_LIVE_FRAMES=0 draws f000 only, as 0.4.4 did.
LIVE_ON = os.environ.get("GPUWM_HEX_LIVE_FRAMES", "1") != "0"
#: Live draws in flight at once: ``auto`` (default) sizes it from the host (:func:`live_slots`); a number fixes it.
LIVE_SLOTS = os.environ.get("GPUWM_HEX_LIVE_FRAMES_SLOTS", "auto")
#: Host memory one live draw (one frame, its views side by side) is budgeted, as a multiple of the frame's history
#: file. MEASURED: see the module's live-draw measurement note (RTX 5090, Arizona zoom globe, 550 km core).
LIVE_DRAW_MEMORY_FACTOR = 20.0
#: Cores one live draw keeps busy on average (measured beside the factor above).
LIVE_DRAW_CORES = 4
#: The share of the host's available memory live draws in flight may plan on (the forecast holds the rest).
LIVE_MEMORY_SHARE = 0.5
#: The run's import gate (ImportGate): a folder the live draws after the first look share, named to each draw in
#: LIVE_IMPORT_GATE_ENV. GPUWM_HEX_LIVE_IMPORT_GATE=0 keeps the draws ungated and the floor as it was.
LIVE_IMPORT_GATE_ENV = "GPUWM_HEX_IMPORT_GATE"
LIVE_IMPORT_GATE = os.environ.get("GPUWM_HEX_LIVE_IMPORT_GATE", "1") != "0"
#: Live draws at least, once the forecast has ended and the import gate is on (FirstLook._floor).
LIVE_FLOOR_AFTER_FORECAST = 2
#: What a view's converter, import or render is planned at before one of its kind has been measured in this run
#: (products_door.RENDERER_MEMORY_BYTES, the renderer's own floor).
GATE_DEFAULT_PEAK = 12 * 1024 ** 3
#: The children the gate holds (render_door._run's log prefixes) and the views it never holds: the core's parts are
#: small (about 1.5 GB a draw) and the core lane must never wait behind the other views.
GATE_PREFIXES = ("CONVERT", "CATALOG", "RENDER")
GATE_EXEMPT_VIEWS = ("refined-core",)
GATE_POLL_SECONDS = 1.0
#: A live part that draws only the products the release added (GPUWM_HEX_LIVE_ADDED=only) yields at the gate to every
#: other part: its children start only while no other child waits.
LIVE_ADDED_ENV = "GPUWM_HEX_LIVE_ADDED"

#: Draws above that floor while the host has room for one more: the cores nothing but the comparison sheets (nice 15
#: and below) is using, and the memory one draw has been seen to take. THE BREAKAGE THIS PREVENTS (WOOF proof
#: the recorded run, a 24 h 128 -> 2 km zoom globe with 15-minute maps on a 16-core one-card box, 2026-11-15): the
#: floor was 4 draws (16 cores / 4, and half the memory at 20 history files a draw), the forecast ended after 44 min
#: with 22 of 97 frames drawn, and the other 75 took 2 h 37 min more at the same pace as beside the forecast (about
#: 125 s a frame), with the card idle: the four draws did not use the cores the forecast gave back.
#: GPUWM_HEX_LIVE_FRAMES_ADAPT=0 keeps the floor alone; a fixed GPUWM_HEX_LIVE_FRAMES_SLOTS does too.
LIVE_ADAPT = os.environ.get("GPUWM_HEX_LIVE_FRAMES_ADAPT", "1") != "0"
#: Idle cores (over the last LIVE_ROOM_WINDOW s) one more draw needs, and how often one more may start: each new
#: draw's load is seen before the next is started.
LIVE_ROOM_CORES = float(os.environ.get("GPUWM_HEX_LIVE_ROOM_CORES", "2"))
LIVE_ROOM_EVERY = float(os.environ.get("GPUWM_HEX_LIVE_ROOM_EVERY_S", "20"))
LIVE_ROOM_WINDOW = 15.0
#: Processes at this nice or above do not count as busy: they give way to the draws (the comparison sheets, nice 15).
LIVE_ROOM_NICE = 15
#: The host memory kept free whatever the draws need (a share of the total), and the margin on a draw's measured peak.
LIVE_MEMORY_RESERVE = 0.15
LIVE_DRAW_PEAK_MARGIN = 1.3


def _cores() -> int:
    """The cores this process may run on (its CPU affinity), else the host's count: what the floor (live_slots) and
    each draw's thread share (_live_draw_threads) are both sized on. THE BREAKAGE THIS PREVENTS (keep-pace measurement,
    test host, 9 Dec 2026, hex-region r600 on gpuwm-hex 0.7.6 held to 8 of the host's 24 cores): the floor counted the
    host's 24 cores (6 draws) and the share the process's 8, so each draw after the first look ran on 8 // 6 = 1
    thread and took 5.5 s, against 2.0 s for the same draws on 8 threads."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def available_memory_bytes() -> int | None:
    """``MemAvailable`` from ``/proc/meminfo``; ``None`` where there is no such file."""

    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def live_slots(frame_bytes: int, *, available: int | None = None, cpus: int | None = None,
               setting: str | None = None) -> int:
    """Live draws in flight at once, from the host: half of its available memory at
    :data:`LIVE_DRAW_MEMORY_FACTOR` history files a draw, and :data:`LIVE_DRAW_CORES` cores a draw. One where the
    memory cannot be read (a guess that is too high is an out-of-memory kill beside the forecast)."""

    setting = LIVE_SLOTS if setting is None else setting
    if str(setting).strip().lower() != "auto":
        try:
            return max(1, int(setting))
        except (TypeError, ValueError):
            return 1
    if available is None:
        available = available_memory_bytes()
    if available is None or frame_bytes <= 0:
        return 1
    cpus = cpus or _cores()
    by_memory = int(LIVE_MEMORY_SHARE * available // max(1.0, LIVE_DRAW_MEMORY_FACTOR * frame_bytes))
    by_cores = cpus // LIVE_DRAW_CORES
    return max(1, min(by_memory, by_cores))


#: The frames, joined by os.pathsep, over which a core-lane part draws its hour's windowed maps (products_door).
LIVE_SERIES_ENV = "GPUWM_HEX_LIVE_SERIES"
#: In live-frames.json's windowed_live_views: every view a "rest" part draws (all but refined-core).
REST_VIEWS = "rest-part-views"


def closed_frames(forecast: Path) -> list[Path]:
    """Every frame the forecast has closed, in the order it closed them: its history-ready list, else the frames whose
    durable sidecar names their full size."""
    out: list[Path] = []
    try:
        for line in (forecast / READY).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("path") and Path(row["path"]) not in out:
                out.append(Path(row["path"]))
    except OSError:
        pass
    if out:
        return out
    for sidecar in sorted(forecast.glob(DURABLE)):
        frame = sidecar.with_name(sidecar.name[: -len(".durable.json")])
        try:
            if frame.stat().st_size == int(json.loads(sidecar.read_text(encoding="utf-8"))["bytes"]):
                out.append(frame)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


#: Threads each live draw after the first look runs (RAYON_NUM_THREADS): "auto" the host's cores over the draws
#: in flight at the floor (live_slots), "0" every core (the renderer's own default, as before). THE BREAKAGE THIS
#: PREVENTS (a recorded run, a 24 h 128 -> 2 km zoom globe on a 16-core one-card box, 2026-11-16):
#: four draws each ran three views side by side on every core, about 100 runnable threads on 16 cores (load average
#: 93-98) the whole run, so a one-core job beside them (the live 3D pack) got almost nothing.
LIVE_DRAW_THREADS = os.environ.get("GPUWM_HEX_LIVE_DRAW_THREADS", "auto")


def _live_draw_threads(slots) -> dict:
    """The environment one live draw adds for its share of the cores (LIVE_DRAW_THREADS): {} for every core."""
    setting = str(LIVE_DRAW_THREADS).strip().lower()
    if setting == "auto":
        threads = max(1, _cores() // max(1, int(slots or 1)))
    else:
        try:
            threads = int(setting)
        except ValueError:
            return {}
    return {"RAYON_NUM_THREADS": str(threads)} if threads > 0 else {}


def _meminfo() -> tuple[int | None, int | None]:
    """(MemTotal, MemAvailable) in bytes from /proc/meminfo; None for each it does not give."""
    total = available = None
    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return total, available


def gated_view(command) -> str | None:
    """The view a converter, import or render command works for (its render-<view> folder), or None when the gate
    does not hold it: no such folder, or a core view (GATE_EXEMPT_VIEWS, refined-core and refined-core-N)."""
    import re

    text = " ".join(str(part) for part in command)
    found = re.search(r"/render-([a-z0-9-]+?)(?:-series|-rest)?/", text)
    if not found:
        return None
    view = found.group(1)
    if any(view == name or view.startswith(name + "-") for name in GATE_EXEMPT_VIEWS):
        return None
    return view


def _rss(pid: int) -> int:
    """A process's resident bytes now (VmRSS), 0 when it is gone."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _hwm(pid: int) -> int:
    """A process's resident peak so far (VmHWM), 0 when it is gone."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


class ImportGate:
    """One run's gate on the live draws' memory-heavy children (a view's converter, CATALOG import and RENDER; the core
    views are never held), shared by every draw process through a folder: slot files held by flock, so a slot is free
    the moment its holder exits, is killed or crashes, and a peaks file of what each kind of child has been measured
    to hold. A child starts at once when no other holds a slot; else only when MemAvailable, less LIVE_MEMORY_RESERVE
    of the host and what the running ones may still grow to (their measured peak less their resident size now), covers
    its own measured peak. A low child (an added-products part's) also waits while any other child waits, so a later
    pass never takes the room an earlier pass is waiting for. Each admission and each wait is printed with those figures.

    THE BREAKAGE THIS PREVENTS (96 -> 3 km zoom globe, 400 km core, convection_permitting, 6 h, gpuwm-hex 0.7.6
    on g7e.2xlarge, 8 vCPU, 62.3 GiB and no swap, 10 Dec 2026): two rest parts (context, globe and cyclone views side by
    side) took 15.8-32.2 GB each and ran 55 s sooner than one at a time, but nothing kept two of them from reaching their
    peaks together, about 64 GB beside the forecast's leftovers: an out-of-memory kill of a live draw. The peaks are the
    views' imports, so the gate holds those, not the whole part, and the floor may go to two parts once the forecast has
    ended."""

    def __init__(self, folder, slots: int = 8):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.slots = max(1, int(slots))

    def _peaks(self) -> dict:
        try:
            return json.loads((self.folder / "peaks.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def peak(self, key: str) -> int:
        return int(self._peaks().get(key) or GATE_DEFAULT_PEAK)

    def record(self, key: str, peak: int) -> None:
        import fcntl

        with open(self.folder / "peaks.lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            peaks = self._peaks()
            if peak > int(peaks.get(key) or 0):
                peaks[key] = int(peak)
                temporary = self.folder / f".peaks.{os.getpid()}.{threading.get_ident()}.tmp"
                temporary.write_text(json.dumps(peaks, sort_keys=True), encoding="utf-8")
                os.replace(temporary, self.folder / "peaks.json")

    def _holders(self, mine=None) -> list[dict]:
        """The slots others hold now (a slot file no one can lock), with what each wrote: key, need, pid."""
        import fcntl

        out = []
        for index in range(self.slots):
            path = self.folder / f"slot-{index}"
            if mine is not None and mine[0] == index:
                continue
            with open(path, "a+") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    probe.seek(0)
                    try:
                        out.append(json.loads(probe.read() or "{}"))
                    except ValueError:
                        out.append({})
                    continue
                fcntl.flock(probe, fcntl.LOCK_UN)
        return out

    def _take(self):
        """A free slot (index, open file holding its flock), or None."""
        import fcntl

        for index in range(self.slots):
            stream = open(self.folder / f"slot-{index}", "a+")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                stream.close()
                continue
            return index, stream
        return None

    @staticmethod
    def _write(slot, info: dict) -> None:
        stream = slot[1]
        stream.seek(0)
        stream.truncate()
        stream.write(json.dumps(info))
        stream.flush()

    def _others_waiting(self, mine) -> int:
        """Children waiting at the gate now, other than ``mine`` (each holds a flock on its wait-* file while it waits)."""
        import fcntl

        count = 0
        for path in self.folder.glob("wait-*"):
            if path == mine:
                continue
            with open(path, "a+") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    count += 1
                    continue
                fcntl.flock(probe, fcntl.LOCK_UN)
            try:
                path.unlink()       # a waiter that is gone
            except OSError:
                pass
        return count

    def admit(self, key: str, *, low: bool = False, say=print, meminfo=None, sleep=time.sleep):
        """Wait for room for one ``key`` child and hold a slot for it: (index, open file). Release with release().
        ``low``: an added-products part's child, which also waits while any other child waits."""
        import fcntl

        meminfo = meminfo or _meminfo
        need = self.peak(key)
        began, waited_said = time.monotonic(), False
        mark = self.folder / f"wait-{os.getpid()}-{threading.get_ident()}"
        marker = None
        try:
            while True:
                with open(self.folder / "gate.lock", "a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    holders = self._holders()
                    total, available = meminfo()
                    growing = sum(max(0, int(h.get("need") or 0) - _rss(int(h.get("pid") or 0))) for h in holders)
                    reserve = int(LIVE_MEMORY_RESERVE * (total or 0))
                    room = None if available is None else available - reserve - growing
                    ahead = self._others_waiting(mark) if low else 0
                    if not ahead and (not holders or (room is not None and room >= need)):
                        slot = self._take()
                        if slot is not None:
                            self._write(slot, {"key": key, "need": need, "pid": os.getpid()})
                            waited = time.monotonic() - began
                            say(f"IMPORT-GATE admit {key}{' low' if low else ''} need={need / 2**30:.1f}G available="
                                f"{(available or 0) / 2**30:.1f}G reserve={reserve / 2**30:.1f}G growing="
                                f"{growing / 2**30:.1f}G beside={len(holders)} waited={waited:.1f}s")
                            return slot
                    if marker is None and not low:
                        marker = open(mark, "a+")
                        fcntl.flock(marker, fcntl.LOCK_EX)
                if not waited_said:
                    say(f"IMPORT-GATE wait {key}{' low' if low else ''} need={need / 2**30:.1f}G available="
                        f"{(available or 0) / 2**30:.1f}G reserve={reserve / 2**30:.1f}G growing="
                        f"{growing / 2**30:.1f}G beside={len(holders)} waiting-ahead={ahead}")
                    waited_said = True
                sleep(GATE_POLL_SECONDS)
        finally:
            if marker is not None:
                marker.close()
                try:
                    mark.unlink()
                except OSError:
                    pass

    def started(self, slot, key: str, need: int, pid: int) -> None:
        self._write(slot, {"key": key, "need": need, "pid": pid})

    @staticmethod
    def release(slot) -> None:
        import fcntl

        try:
            fcntl.flock(slot[1], fcntl.LOCK_UN)
        finally:
            slot[1].close()


def run_gated(command, *, gate_dir, log_prefix: str, env=None) -> subprocess.CompletedProcess:
    """render_door._run for a gated child: admitted by the run's ImportGate, its resident peak measured while it runs
    (VmHWM, every 0.5 s) and kept as the peak of its kind (view and prefix) for the next admission."""
    view = gated_view(command)
    gate = ImportGate(gate_dir)
    key = f"{view}:{log_prefix}"
    low = os.environ.get(LIVE_ADDED_ENV, "").strip().lower() == "only"
    slot = gate.admit(key, low=low, say=lambda text: print(text, flush=True))
    try:
        proc = subprocess.Popen([str(part) for part in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, errors="replace", env=env)
        gate.started(slot, key, gate.peak(key), proc.pid)
        seen = {"peak": 0}
        done = threading.Event()

        def watch():
            while not done.wait(0.5):
                seen["peak"] = max(seen["peak"], _hwm(proc.pid))

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            stdout, stderr = proc.communicate()
        finally:
            done.set()
            watcher.join()
        if seen["peak"]:
            gate.record(key, seen["peak"])
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    finally:
        gate.release(slot)


class HostRoom:
    """What the host has free for one more live draw, read from /proc on Linux: idle cores (all of /proc/stat's busy
    time less what processes at LIVE_ROOM_NICE or above used) and each running draw's memory (its process tree's
    resident set). ``sample`` returns None where /proc cannot be read: then no draw is started above the floor."""

    def __init__(self):
        try:
            self.cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            self.cpus = os.cpu_count() or 1
        try:
            self.tick, self.page = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            self.tick, self.page = 100, 4096
        self.last: tuple[float, int, dict[int, int]] | None = None
        self.window: list[tuple[float, float]] = []   # (seconds, idle cores) per sample, the last LIVE_ROOM_WINDOW s

    @staticmethod
    def _busy_ticks() -> int | None:
        try:
            with open("/proc/stat", encoding="ascii") as stream:
                fields = stream.readline().split()
            if fields[0] != "cpu":
                return None
            # user nice system idle iowait irq softirq steal: busy is all but idle and iowait.
            values = [int(v) for v in fields[1:9]]
            return sum(values) - values[3] - values[4]
        except (OSError, ValueError, IndexError):
            return None

    def _procs(self) -> dict[int, tuple[int, int, int, int]]:
        """pid -> (ppid, cpu ticks, nice, resident bytes) of every process."""
        out = {}
        try:
            entries = os.listdir("/proc")
        except OSError:
            return out
        for name in entries:
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as stream:
                    text = stream.read()
                rest = text[text.rindex(")") + 2:].split()
                out[int(name)] = (int(rest[1]), int(rest[11]) + int(rest[12]), int(rest[16]), int(rest[21]) * self.page)
            except (OSError, ValueError, IndexError):
                continue
        return out

    def sample(self, draws: list[int]) -> dict | None:
        """Idle cores over the window, and each draw's tree memory now ({pid: bytes}); None without /proc."""
        busy, procs = self._busy_ticks(), self._procs()
        if busy is None or not procs:
            return None
        now = time.monotonic()
        low = {pid: ticks for pid, (_pp, ticks, nice, _rss) in procs.items() if nice >= LIVE_ROOM_NICE}
        if self.last is not None and now - self.last[0] > 0.5:
            seconds = now - self.last[0]
            low_used = sum(ticks - self.last[2].get(pid, 0) for pid, ticks in low.items()
                           if ticks >= self.last[2].get(pid, 0))
            busy_cores = max(0.0, (busy - self.last[1] - low_used) / self.tick / seconds)
            self.window.append((seconds, max(0.0, self.cpus - busy_cores)))
            total = 0.0
            for i in range(len(self.window) - 1, -1, -1):   # the newest samples that span the window
                total += self.window[i][0]
                if total >= LIVE_ROOM_WINDOW:
                    self.window = self.window[i:]
                    break
        if self.last is None or now - self.last[0] > 0.5:
            self.last = (now, busy, low)
        children: dict[int, list[int]] = {}
        for pid, (ppid, *_rest) in procs.items():
            children.setdefault(ppid, []).append(pid)
        memory = {}
        for root in draws:
            todo, seen, rss = [root], set(), 0
            while todo:
                pid = todo.pop()
                if pid in seen or pid not in procs:
                    continue
                seen.add(pid)
                rss += procs[pid][3]
                todo += children.get(pid, [])
            memory[root] = rss
        span = sum(s for s, _ in self.window)
        idle = sum(s * c for s, c in self.window) / span if span >= LIVE_ROOM_WINDOW * 0.6 else None
        return {"idle_cores": idle, "memory": memory}


class FirstLook(threading.Thread):
    def __init__(self, forecast: Path, *, grid: Path | str, init: Path | str, start_time: str, out: Path | str,
                 case: str, extra: Sequence[str] = (), poll_seconds: float = 0.5, log: Path | None = None,
                 receipt: Path | str | None = None, gate: threading.Semaphore | None = None):
        super().__init__(name="first-look", daemon=True)
        self.forecast, self.out, self.case = Path(forecast), Path(out), case
        self.argv = ["products", "--mesh", str(grid), "--init", str(init), "--simulation-start", start_time,
                     "--out", str(out), "--case", case, *extra]
        self.poll, self.log = poll_seconds, Path(log) if log else Path(forecast).parent / "first-look.log"
        self.receipt_path = Path(receipt) if receipt else self.forecast.parent / LIVE_RECEIPT
        self.gate = gate
        self.stopped = threading.Event()
        self.result: dict = {"status": "waiting"}
        self.live: dict = {"out": str(self.out), "case": case, "frames": [], "drawn": [], "stat": {}, "products": [],
                           "draws": []}
        self.lock = threading.Lock()
        self.running: dict[subprocess.Popen, dict] = {}
        self.slots: int | None = None
        # Draws above the floor (more_room): the host's room, the largest memory one finished draw took, when the last
        # draw above the floor started, and the most draws in flight at once.
        self.room: HostRoom | None = None
        self.draw_peak = 0
        self.more_at = 0.0
        self.most = 0
        self.left = 0   # frames still waiting behind the draw being started (_draw_threads)
        # The core lane (_core_lane_on): the frames whose core draw has started, and each lane frame's parts' exits.
        self.cored: set[str] = set()
        self.parts: dict[str, dict[str, int]] = {}

    def more_room(self) -> bool:
        """Whether one more draw may start above the floor: adaptive sizing on (LIVE_ADAPT, slots "auto", no shared
        gate), one draw seen to its end (its memory is known), fewer draws than cores, none started above the floor in
        the last LIVE_ROOM_EVERY s, at least LIVE_ROOM_CORES idle cores, and the memory for one more beside the draws
        in flight (each held at the measured peak, LIVE_DRAW_PEAK_MARGIN on top), with LIVE_MEMORY_RESERVE of the host
        kept free."""
        if not LIVE_ADAPT or self.gate is not None or str(LIVE_SLOTS).strip().lower() != "auto" or self.room is None:
            return False
        now = time.monotonic()
        if not self.draw_peak or len(self.running) >= self.room.cpus or now - self.more_at < LIVE_ROOM_EVERY:
            return False
        seen = self.live.get("room_last") or {}
        if seen.get("idle_cores") is None or seen["idle_cores"] < LIVE_ROOM_CORES:
            return False
        total, available = _meminfo()
        if total is None or available is None:
            return False
        need = max(self.draw_peak * LIVE_DRAW_PEAK_MARGIN, 1.0)
        growing = sum(max(0.0, need - info.get("rss", 0)) for info in self.running.values())
        return available - LIVE_MEMORY_RESERVE * total - growing >= need

    def _first_frame(self) -> Path | None:
        ready = self.forecast / READY
        while True:
            stopping = self.stopped.is_set()  # read once more after the stop, so a frame listed just before it counts
            try:
                for line in ready.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if row.get("path"):
                        return Path(row["path"])
            except (OSError, ValueError):
                pass
            # Executors that write no history-ready.jsonl (the variable-resolution door's) still write each frame's
            # durable sidecar after the frame itself: the earliest frame whose sidecar names its full size is done.
            for sidecar in sorted(self.forecast.glob(DURABLE)):
                frame = sidecar.with_name(sidecar.name[: -len(".durable.json")])
                try:
                    if frame.stat().st_size == int(json.loads(sidecar.read_text(encoding="utf-8"))["bytes"]):
                        return frame
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            if stopping:
                return None
            self.stopped.wait(self.poll)

    def run(self) -> None:
        began = time.monotonic()
        receipt = self.receipt_path
        if LIVE_ON:
            self._save(receipt)  # before the first look, so a host sees it first
        else:
            # A receipt left by an earlier run in this folder would let the full pass skip frames this run never rendered.
            receipt.unlink(missing_ok=True)
        frame = self._first_frame()
        if frame is None:
            self.result = {"status": "no-frame"}
            return
        waited = time.monotonic() - began
        if not LIVE_ON:
            argv = [sys.executable, "-m", "hexcore.cli", self.argv[0], "--history", str(frame), *self.argv[1:]]
            drawn = time.monotonic()
            with self.gate or nullcontext(), self.log.open("w", encoding="utf-8") as stream:
                rc = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT).returncode
            self.result = {"status": "drawn" if rc == 0 else "failed", "returncode": rc, "frame": str(frame),
                           "frame_wait_seconds": round(waited, 1), "draw_seconds": round(time.monotonic() - drawn, 1),
                           "log": str(self.log)}
            return
        self.result = {"status": "drawing", "frame": str(frame), "frame_wait_seconds": round(waited, 1),
                       "log": str(self.log)}
        try:
            self._follow(first=frame)
        except Exception as error:  # nothing here fails the run: the full pass draws every frame
            self.live["stopped"] = f"{type(error).__name__}: {error}"
            self._save(receipt)

    def _core_lane_on(self) -> bool:
        """Whether each frame after the first look is drawn in two parts: its refined-core view the moment the frame is
        closed, outside the draw slots, and every other view in a slot (products_door.live_part). On unless
        GPUWM_HEX_LIVE_CORE_LANE=0, for a single run (no shared gate) whose first look has drawn a refined-core view.
        THE WAIT THIS REMOVES (gpuwm-hex 0.7.6, 96 -> 3 km zoom globe, 8 cores, 9 Dec 2026): each hour's core
        maps waited for a draw slot behind the hours before (two slots, each holding a 1.3-1.6 M-point context or
        globe import), landing 80-150 s after the forecast closed the hour, the last at 711 s of a 919 s run."""
        if os.environ.get("GPUWM_HEX_LIVE_CORE_LANE", "1").strip() == "0" or self.gate is not None:
            return False
        return (self.out / self.case / "refined-core").is_dir()

    def _core_prefix(self, frame: Path) -> list[Path]:
        """Every frame the forecast has closed up to and including ``frame``, in time order: the series a core part
        draws its hour's windowed maps over."""
        closed = sorted(set(closed_frames(self.forecast)) | {Path(frame)}, key=lambda p: p.name)
        return [p for p in closed if p.name <= Path(frame).name]

    def _launch(self, frames: list[Path], first: bool, part: str | None = None) -> bool:
        """Start one live draw of ``frames`` (``part``: "core" or "rest" of a core-lane frame, else the whole frame);
        False when the shared gate (an ensemble's) has no room now."""
        if self.gate is not None and not self.gate.acquire(blocking=False):
            return False
        n = len(self.live["draws"]) + len(self.running)
        scratch = self.out.parent / f"{self.out.name}.live-scratch-{n:03d}"
        # A core-lane part also draws its views' windowed maps (1 h and 6 h QPF, UH maxima, run wind maximum) at its
        # hour, over every hour closed so far (products_door live_core_series); the products pass then keeps them.
        series = self._core_prefix(frames[0]) if part in ("core", "rest") and len(frames) == 1 else []
        if len(series) >= 2:
            views = self.live.setdefault("windowed_live_views", [])
            mark = "refined-core" if part == "core" else REST_VIEWS
            if mark not in views:
                views.append(mark)
        else:
            series = []
        if first:
            # The first look: f000 with its point pictures, at normal priority, logged where hosts look for it.
            argv = [sys.executable, "-m", "hexcore.cli", self.argv[0], "--history", *map(str, frames), *self.argv[1:],
                    "--scratch", str(scratch), "--keep-frame-cache"]
            log = self.log
        else:
            argv = [sys.executable, "-m", "hexcore.cli", self.argv[0], *self.argv[1:], "--no-points",
                    "--keep-frame-cache", "--scratch", str(scratch), "--history", *map(str, frames)]
            nice = shutil.which("nice") if LIVE_NICE > 0 else None
            if nice:  # the nice(1) wrapper, not preexec_fn: the door process runs threads
                argv = [nice, "-n", str(LIVE_NICE), *argv]
            log = self.log.with_name(f"live-frames-{n:03d}{'-' + part if part else ''}.log")
        stream = log.open("w", encoding="utf-8")
        try:
            # GPUWM_HEX_LIVE_DRAW: a draw of frames while the forecast runs, not the view's end (products_door
            # write_columns_index folds no series; the products pass writes each view's series once).
            # Each draw after the first look runs its converters and renderers on its share of the cores
            # (_live_draw_threads), not every core each.
            # One OpenBLAS thread in the draw's own Python (unless the host names a count): the door's few small
            # array calls left a pool of BLAS threads spinning on every core. THE COST THIS REMOVES (gpuwm-hex 0.7.6
            # zoom globe, 9 Dec 2026): 44 of a draw's 48 Python CPU s (blas_thread_server), about 300 CPU s
            # of the run on 8 cores; the pictures and column files the same bytes.
            proc = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                    env={**os.environ, "GPUWM_HEX_LIVE_DRAW": "1",
                                         "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
                                         **({"GPUWM_HEX_LIVE_PART": part} if part else {}),
                                         **({LIVE_SERIES_ENV: os.pathsep.join(map(str, series))} if series else {}),
                                         **({} if first else self._draw_threads()),
                                         **({} if first or not LIVE_IMPORT_GATE else
                                            {LIVE_IMPORT_GATE_ENV: str(self._gate_dir())})})
        except OSError:
            stream.close()
            if self.gate is not None:
                self.gate.release()
            raise
        self.running[proc] = {"frames": frames, "began": time.monotonic(), "scratch": scratch, "stream": stream,
                              "first": first, "beside": len(self.running), "part": part}
        return True

    def _gate_dir(self) -> Path:
        """The run's import gate folder (ImportGate), beside the draws' scratch folders."""
        return self.out.parent / f"{self.out.name}.import-gate"

    def _floor(self) -> int:
        """Whole draws (not core parts) in flight at the least: the floor (live_slots) while the forecast runs; once it
        has ended and the import gate holds the views' children, LIVE_FLOOR_AFTER_FORECAST. MEASURED (zoom
        globe, g7e.2xlarge, 8 vCPU, 62.3 GiB, 10 Dec 2026): the floor was one draw on 62 GiB, and two rest parts at once
        after the forecast ended the run 55 s sooner (20.80 against 21.71 min), every picture the same bytes; the gate
        keeps their imports from reaching their peaks together."""
        floor = self.slots or 1
        if self.stopped.is_set() and LIVE_IMPORT_GATE and self.gate is None:
            floor = max(floor, LIVE_FLOOR_AFTER_FORECAST)
        return floor

    def _draw_threads(self) -> dict:
        """The environment for one live draw's share of the cores. While the forecast runs: the floor's share
        (_live_draw_threads). Once it has ended (finish), the cores are the draws': each draw then started runs on every
        core. A draw's thread count is fixed for its whole life and the draws beside it end long before it does, so a
        share taken at its start leaves cores idle from then on. THE COST THIS REMOVES (gpuwm-hex 0.7.6, 96 ->
        3 km zoom globe, 8 vCPU g7e.2xlarge, 10 Dec 2026): draws started after the forecast took 8 // (running +
        waiting + 1) = 2 threads and ran on alone, one rest part on 2.0 cores for 340 s with the card idle; 2,262 of
        4,184 vCPU-s were idle from the forecast's end. Before that (9 Dec), the last hour's draw ran on the floor's 4
        threads with the other 4 cores free. Draws side by side on every core cost nothing measured (two draws at 8
        threads each against 4 on 8 cores: 204.7 against 203.1 s)."""
        if self.stopped.is_set() and str(LIVE_DRAW_THREADS).strip().lower() == "auto":
            return {"RAYON_NUM_THREADS": str(_cores())}
        return _live_draw_threads(self.slots)

    def _reap(self) -> None:
        for proc, info in list(self.running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del self.running[proc]
            self.draw_peak = max(self.draw_peak, int(info.get("peak", 0)))
            info["stream"].close()
            if self.gate is not None:
                self.gate.release()
            shutil.rmtree(info["scratch"], ignore_errors=True)
            seconds = round(time.monotonic() - info["began"], 1)
            if info["first"]:
                self.result.update(status="drawn" if rc == 0 else "failed", returncode=rc, draw_seconds=seconds)
            self._record(info["frames"], rc, seconds, self.receipt_path, peak=int(info.get("peak", 0)),
                         beside=info.get("beside", 0), part=info.get("part"))

    def _follow(self, first: Path) -> None:
        """Draw every frame the forecast closes, each the moment it is closed, several draws at once, until finish()
        (the forecast has ended) and every closed frame is drawn.

        THE BREAKAGE THIS PREVENTS (an Arizona 96 -> 3 km zoom globe, 36 h, 8 x RTX PRO 6000, gpuwm-hex 0.4.10,
        2026-10-30): the forecast closed a frame every 22 s, but one draw ran at a time and took up to eight waiting
        frames (one import after another inside each view), so f000 took 361 s, f001-f008 15 min, and the forecast
        ended with 9 of 37 frames drawn; its products pass then waited 8.5 min for that draw before it began. One
        frame per draw, as many draws at once as the host's memory and cores carry (live_slots), keeps the maps
        level with the forecast."""

        drawn: set[str] = set()
        pending_first = [first]
        while True:
            self._reap()
            stopping = self.stopped.is_set()  # read before the list, so a frame listed just before the stop counts
            pending = pending_first + [p for p in closed_frames(self.forecast)
                                       if str(p) not in drawn and p != first]
            if self.slots is None:
                try:
                    size = first.stat().st_size
                except OSError:
                    size = 0
                self.slots = live_slots(size)
                self.live["slots"] = self.slots
                self.room = HostRoom() if LIVE_ADAPT else None
            self._measure()
            # The core lane: each closed frame's core view starts at once, beside the slots (_core_lane_on).
            if not pending_first and self._core_lane_on():
                for frame in pending:
                    if str(frame) not in self.cored and self._launch([frame], first=False, part="core"):
                        self.cored.add(str(frame))
            whole = lambda: sum(1 for info in self.running.values() if info.get("part") != "core")  # noqa: E731
            while pending and (whole() < self._floor() or self.more_room()):
                frame = pending[0]
                above = whole() >= self._floor()
                self.left = len(pending) - 1
                is_first = bool(pending_first) and frame == first
                if not self._launch([frame], first=is_first,
                                    part="rest" if not is_first and str(frame) in self.cored else None):
                    break
                if above:
                    self.more_at = time.monotonic()
                self.most = max(self.most, len(self.running))
                self.live["slots_most"] = self.most
                pending.pop(0)
                if pending_first:
                    pending_first = []
                drawn.add(str(frame))
            if stopping and not pending and not self.running:
                return
            time.sleep(self.poll)

    def _measure(self) -> None:
        """Every 5 s: the host's idle cores and each running draw's memory (HostRoom), kept on the draw (its peak) and
        in the receipt (room_last, draw_peak_bytes)."""
        if self.room is None or time.monotonic() - getattr(self, "_measured", 0.0) < 5.0:
            return
        self._measured = time.monotonic()
        try:
            seen = self.room.sample([proc.pid for proc in self.running])
        except Exception:  # noqa: BLE001 - sizing never stops the draws: the floor stands
            seen = None
        if seen is None:
            self.live["room_last"] = None
            return
        for proc, info in self.running.items():
            rss = seen["memory"].get(proc.pid, 0)
            info["rss"] = rss
            info["peak"] = max(int(info.get("peak", 0)), rss)
        self.live["room_last"] = {"idle_cores": None if seen["idle_cores"] is None else round(seen["idle_cores"], 2),
                                  "running": len(self.running)}
        self.live["draw_peak_bytes"] = max([self.draw_peak, *(int(i.get("peak", 0)) for i in self.running.values())])

    def _record(self, frames: list[Path], rc: int, seconds: float, receipt: Path, peak: int = 0,
                beside: int = 0, part: str | None = None) -> None:
        """One draw in the receipt: the frames it took, its memory peak and the draws in flight when it started, and on
        exit 0 each frame's identity and the products drawn. A core-lane frame counts as drawn (so the full pass does
        not draw it again) once both its parts have ended, both with exit 0."""
        with self.lock:
            done = rc == 0
            if part:
                for path in frames:
                    self.parts.setdefault(path.name, {})[part] = rc
                states = [self.parts.get(path.name, {}) for path in frames]
                done = all(set(st) == {"core", "rest"} and not any(st.values()) for st in states)
                ended = all(set(st) == {"core", "rest"} for st in states)
            else:
                ended = True
            if ended:
                self.live["frames"] += [p.name for p in frames]
            self.live["draws"].append({"frames": len(frames), "first": frames[0].name, "returncode": rc,
                                       "seconds": seconds, "peak_bytes": peak, "beside": beside,
                                       **({"part": part} if part else {})})
            if done:
                for path in frames:
                    try:
                        st = path.stat()
                    except OSError:
                        continue
                    self.live["drawn"].append(path.name)
                    self.live["stat"][path.name] = [st.st_size, st.st_mtime_ns]
                try:
                    manifest = json.loads((self.out / self.case / "products-manifest.json").read_text(encoding="utf-8"))
                    products = set(self.live["products"])
                    for view in manifest.get("views") or ():
                        listed = view.get("products_drawn") or ()
                        products.update(p.strip() for p in (listed.split(",") if isinstance(listed, str) else listed)
                                        if p and p.strip())
                    self.live["products"] = sorted(products)
                except (OSError, ValueError, AttributeError):
                    pass
            self._save(receipt)

    def receipt(self) -> Path | None:
        """``live-frames.json`` when a live draw (f000 included) rendered a frame with exit 0, else None: what the
        full pass takes as ``products --live-frames``."""
        return self.receipt_path if self.live["drawn"] else None

    def _save(self, receipt: Path) -> None:
        try:
            temporary = receipt.with_name(f".{receipt.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"schema": "gpuwm-hex.live-frames/v1", **self.live}, indent=1) + "\n",
                                 encoding="utf-8")
            os.replace(temporary, receipt)
        except OSError:
            pass

    def finish(self, timeout: float | None = None) -> dict:
        """The forecast has ended: draw the frames it closed that no draw has taken yet, let every draw land (up to
        ``timeout``), then stop."""
        self.stopped.set()
        self.join(timeout)
        if self.is_alive():
            for proc in list(self.running):
                if proc.poll() is None:
                    proc.terminate()
            self.join(30)
        receipt = self.receipt()
        return {**self.result, "live": {"frames": len(self.live["frames"]), "draws": len(self.live["draws"]),
                                        "drawn": len(self.live["drawn"]), "slots": self.slots, "slots_most": self.most,
                                        "draw_peak_bytes": self.live.get("draw_peak_bytes"),
                                        "receipt": str(receipt) if receipt else None}}
