#!/usr/bin/env python3
"""
orchestrator.py — multi-GPU 4K upscale (video-segment + NVENC).

Pipeline per pod:
  1. SEGMENT  ffmpeg splits SOURCE into keyframe-aligned segment files (stream
              copy, one fast pass, audio dropped).
  2. UPSCALE  each segment -> VHS_LoadVideoPath -> ImageUpscaleWithModel ->
              VHS_VideoCombine(NVENC) -> a 4K mp4, fanned across all GPUs.
  3. ASSEMBLE concat the upscaled segments (stream copy) + mux SOURCE's audio.

One deliverable: <name>_4k.mp4.

Commands:  speedtest | run | all | status      (config via config.env)
"""
from __future__ import annotations

import sys as _g
for _s in (_g.stdout, _g.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

try:
    import requests
except ImportError:
    sys.exit("pip install --break-system-packages requests")

import workflows

HERE = Path(__file__).resolve().parent
COMFYOUT = HERE / "comfyout"


# ───────────────────────────── config
def _i(n, d): return int(os.environ.get(n, d))
def _f(n, d): return float(os.environ.get(n, d))


@dataclass
class Cfg:
    source: Path
    work: Path
    gpus: int
    base_port: int
    seg_seconds: int
    upscale_model: str
    out_format: str
    bitrate_mbit: int
    force_uhd: bool
    gpu_hourly: float
    confirm: bool
    prompt_timeout: int
    max_attempts: int

    @property
    def ports(self): return [self.base_port + i for i in range(self.gpus)]


def load_cfg() -> Cfg:
    src = os.environ.get("SOURCE", "").strip()
    if not src:
        sys.exit("SOURCE not set — `set -a; . config.env; set +a` first")
    source = Path(src)
    if not source.exists():
        sys.exit(f"SOURCE missing: {source}")
    work = Path(os.environ["WORK"]) if os.environ.get("WORK", "").strip() \
        else source.with_name(source.stem + "_work")
    if os.environ.get("VHS_LOADER"):
        workflows.VHS_LOADER = os.environ["VHS_LOADER"]
    return Cfg(
        source=source, work=work,
        gpus=_i("GPUS", 3), base_port=_i("BASE_PORT", 8190),
        seg_seconds=_i("SEG_SECONDS", 6),
        upscale_model=os.environ.get("UPSCALE_MODEL", "RealESRGAN_x2plus.pth"),
        out_format=os.environ.get("OUT_FORMAT", "video/nvenc_h264-mp4"),
        bitrate_mbit=_i("OUT_BITRATE_MBIT", 40),
        force_uhd=_i("FORCE_UHD", 0) == 1,
        gpu_hourly=_f("GPU_HOURLY", 0.89),
        confirm=_i("CONFIRM", 0) == 1,
        prompt_timeout=_i("PROMPT_TIMEOUT", 900),
        max_attempts=_i("MAX_ATTEMPTS", 3),
    )


# ───────────────────────────── ffmpeg
def run(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def probe(src: Path) -> dict:
    o = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate,nb_frames,width,height,duration",
             "-of", "json", str(src)])
    st = json.loads(o)["streams"][0]
    num, den = (st["r_frame_rate"].split("/") + ["1"])[:2]
    fps = float(num) / float(den or 1)
    nb = st.get("nb_frames")
    nb = int(nb) if nb not in (None, "N/A") else int(round(float(st.get("duration") or 0) * fps))
    audio = bool(run(["ffprobe", "-v", "error", "-select_streams", "a",
                      "-show_entries", "stream=index", "-of", "csv=p=0", str(src)]).strip())
    return {"fps": fps, "frames": nb, "w": int(st["width"]), "h": int(st["height"]), "audio": audio}


def segment_source(src: Path, seg_dir: Path, seconds: int) -> list[Path]:
    """Keyframe-aligned stream-copy split (fast, audio dropped). Idempotent."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(seg_dir.glob("seg_*.mp4"))
    if existing:
        print(f"  {len(existing)} segments already present in {seg_dir}")
        return existing
    print(f"  segmenting {src.name} -> {seg_dir} ({seconds}s segments, stream copy) ...")
    run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-an", "-c", "copy",
         "-f", "segment", "-segment_time", str(seconds), "-reset_timestamps", "1",
         str(seg_dir / "seg_%05d.mp4")])
    return sorted(seg_dir.glob("seg_*.mp4"))


def seg_frames(p: Path) -> int:
    n = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames", "-of", "default=nw=1:nk=1", str(p)]).strip()
    if n and n != "N/A":
        return int(n)
    # fallback: count
    n = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_read_frames", "-of", "default=nw=1:nk=1", str(p)]).strip()
    return int(n or 0)


def concat_mux(chunks: list[Path], src: Path, out: Path, has_audio: bool):
    lst = out.parent / "_concat.txt"
    lst.write_text("".join(f"file '{c.resolve()}'\n" for c in chunks))
    merged = out.parent / "_merged.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
         "-i", str(lst), "-c", "copy", str(merged)])
    if has_audio:
        run(["ffmpeg", "-y", "-v", "error", "-i", str(merged), "-i", str(src),
             "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
             "-b:a", "256k", "-shortest", str(out)])
        merged.unlink(missing_ok=True)
    else:
        merged.replace(out)
    lst.unlink(missing_ok=True)


# ───────────────────────────── ComfyUI client
def health_ok(port: int) -> bool:
    try:
        return requests.get(f"http://127.0.0.1:{port}/object_info", timeout=10).status_code == 200
    except requests.RequestException:
        return False


def queue_prompt(port: int, graph: dict, cid: str) -> str:
    r = requests.post(f"http://127.0.0.1:{port}/prompt", json={"prompt": graph, "client_id": cid}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f":{port} /prompt rejected ({r.status_code}): {r.text[:400]}")
    return r.json()["prompt_id"]


def wait_for(port: int, pid: str, timeout: int, poll: float = 1.0) -> dict:
    deadline = time.time() + timeout
    while True:
        try:
            h = requests.get(f"http://127.0.0.1:{port}/history/{pid}", timeout=20).json()
        except requests.RequestException as e:
            if time.time() > deadline:
                raise TimeoutError(f":{port} unreachable on {pid}: {e}")
            time.sleep(poll); continue
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(f":{port} error on {pid}: {json.dumps(st)[:500]}")
            if h[pid].get("outputs"):
                return h[pid]["outputs"]
        if time.time() > deadline:
            try:
                requests.post(f"http://127.0.0.1:{port}/interrupt", timeout=10)
            except requests.RequestException:
                pass
            raise TimeoutError(f":{port} prompt {pid} exceeded {timeout}s")
        time.sleep(poll)


def fetch_output(port: int, outputs: dict, dst: Path, timeout: int = 600) -> bool:
    """Grab the produced mp4. Stream it over ComfyUI's /view first — that reads
    from the process that just wrote it, so it's immune to the MFS write/read
    visibility lag an external stat() of `fullpath` would hit. Retry /view a few
    times for the file to flush, then fall back to the reported fullpath."""
    for node in outputs.values():
        for key in ("gifs", "videos", "images"):
            for it in node.get(key, []) or []:
                fn = it.get("filename", "")
                if not fn.lower().endswith((".mp4", ".mkv", ".webm")):
                    continue
                params = {"filename": fn, "subfolder": it.get("subfolder", ""),
                          "type": it.get("type", "output")}
                for _ in range(20):                     # ~20s for the write to land
                    try:
                        r = requests.get(f"http://127.0.0.1:{port}/view",
                                         params=params, timeout=timeout)
                        if r.status_code == 200 and r.content:
                            dst.write_bytes(r.content)
                            return True
                    except requests.RequestException:
                        pass
                    time.sleep(1.0)
                fp = it.get("fullpath")                 # fallback: shared FS
                if fp and Path(fp).exists() and Path(fp).stat().st_size > 0:
                    shutil.copy2(fp, dst)
                    return True
    return False


# ───────────────────────────── job / state
@dataclass
class Job:
    idx: int
    seg: Path
    frames: int
    attempts: int = 0


class State:
    def __init__(self, path: Path):
        self.path = path; self.lock = threading.Lock()
        self.d = {"total": 0, "done": 0, "failed": [], "started": None, "ports": {}}

    def start(self, total, started):
        with self.lock:
            self.d.update(total=total, done=0, failed=[], started=started, ports={}); self._w()

    def done(self, port, idx, frames, ts):
        with self.lock:
            self.d["done"] += frames
            self.d["ports"][str(port)] = {"last_seg": idx, "last_ts": ts}; self._w()

    def beat(self, port, ts):
        with self.lock:
            self.d["ports"].setdefault(str(port), {})["last_ts"] = ts; self._w()

    def fail(self, idx, why):
        with self.lock:
            self.d["failed"].append({"seg": idx, "why": why}); self._w()

    def _w(self):
        t = self.path.with_suffix(".tmp"); t.write_text(json.dumps(self.d, indent=2)); t.replace(self.path)


# ───────────────────────────── pipeline
class Pipeline:
    def __init__(self, cfg: Cfg):
        self.cfg = cfg
        self.info = probe(cfg.source)
        self.fps = self.info["fps"]; self.N = self.info["frames"]
        self.seg_dir = cfg.work / "segs"
        self.up_dir = cfg.work / "up_segs"
        self.parts_dir = cfg.work / "parts"
        self.up_dir.mkdir(parents=True, exist_ok=True)
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        cfg.work.mkdir(parents=True, exist_ok=True)
        self.cid = uuid.uuid4().hex
        self.state = State(cfg.work / "state.json")

    def _upscale_part(self, port: int, seg: Path, idx: int, k: int,
                      skip: int, size: int) -> Path:
        """Upscale frames [skip, skip+size) of one segment on one GPU -> part mp4."""
        partpath = self.parts_dir / f"s{idx:05d}_p{k}.mp4"
        last = "?"
        for attempt in range(self.cfg.max_attempts):
            if not health_ok(port):
                last = "unhealthy"; time.sleep(2); continue
            try:
                # unique prefix defeats ComfyUI's execution cache; flat folder (MFS)
                prefix = f"co{idx:05d}_{k}_{uuid.uuid4().hex[:8]}"
                g = workflows.build_chunk_graph(
                    video=str(seg.resolve()), prefix=prefix, skip=skip, cap=size,
                    upscale_model=self.cfg.upscale_model, fps=self.fps,
                    out_format=self.cfg.out_format, bitrate_mbit=self.cfg.bitrate_mbit,
                    force_uhd=self.cfg.force_uhd)
                pid = queue_prompt(port, g, self.cid)
                outs = wait_for(port, pid, self.cfg.prompt_timeout)
                if fetch_output(port, outs, partpath):
                    self.state.beat(port, time.time())
                    return partpath
                last = "no mp4"
            except Exception as e:
                last = str(e)[:150]
            time.sleep(1)
        raise RuntimeError(f"part {k} on :{port} failed ({last})")

    def _coop_segment(self, idx: int, seg: Path, frames: int):
        """All GPUs on ONE segment: each port takes a contiguous slice of the
        frames in parallel, then the slices concat in order into the 4K mp4."""
        dst = self.up_dir / f"useg_{idx:05d}.mp4"
        if dst.exists() and dst.stat().st_size > 0:
            return
        ports = self.cfg.ports
        base, rem = divmod(frames, len(ports))
        ranges, off = [], 0
        for k in range(len(ports)):
            size = base + (1 if k < rem else 0)
            if size > 0:
                ranges.append((k, ports[k], off, size))
            off += size
        parts: dict[int, Path] = {}
        errs: dict[int, str] = {}

        def work(k, port, skip, size):
            try:
                parts[k] = self._upscale_part(port, seg, idx, k, skip, size)
            except Exception as e:
                errs[k] = str(e)[:150]

        threads = [threading.Thread(target=work, args=r, daemon=True) for r in ranges]
        t0 = time.time()
        for t in threads: t.start()
        for t in threads: t.join()
        if len(parts) != len(ranges):
            raise RuntimeError(f"seg{idx}: only {sorted(parts)} done; errs={errs}")
        ordered = [parts[k] for k, *_ in ranges]
        lst = self.up_dir / f"_cc{idx:05d}.txt"
        lst.write_text("".join(f"file '{p.resolve()}'\n" for p in ordered))
        tmp = dst.with_suffix(".part")
        run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
             "-i", str(lst), "-c", "copy", "-f", "mp4", str(tmp)])  # -f mp4: .part has no inferrable muxer
        os.replace(tmp, dst)
        lst.unlink(missing_ok=True)
        for p in ordered:
            p.unlink(missing_ok=True)
        print(f"  seg{idx:05d} ({frames}f / {len(ranges)} GPUs) {time.time()-t0:.1f}s",
              flush=True)

    def _jobs(self) -> list[Job]:
        segs = segment_source(self.cfg.source, self.seg_dir, self.cfg.seg_seconds)
        return [Job(idx=i, seg=s, frames=seg_frames(s)) for i, s in enumerate(segs)]

    def speedtest(self):
        c = self.cfg
        if not health_ok(c.ports[0]):
            sys.exit(f"port {c.ports[0]} down — run ./bootstrap.sh")
        jobs = self._jobs()
        warm, timed = jobs[0], jobs[1 if len(jobs) > 1 else 0]
        print(f"speedtest: warming seg{warm.idx} then timing seg{timed.idx} "
              f"({timed.frames}f) across {c.gpus} GPUs ...")
        self._coop_segment(warm.idx, warm.seg, warm.frames)
        (self.up_dir / f"useg_{warm.idx:05d}.mp4").unlink(missing_ok=True)
        t0 = time.time()
        self._coop_segment(timed.idx, timed.seg, timed.frames)
        per = (time.time() - t0) / max(1, timed.frames)   # wall s per output frame
        (self.up_dir / f"useg_{timed.idx:05d}.mp4").unlink(missing_ok=True)
        eta = self.N * per / 3600
        cost = eta * c.gpu_hourly * c.gpus
        print("\n── speedtest (coop) ──────────────────────")
        print(f"  {per:.3f}s/4K frame wall ({1/per:.2f} fps with {c.gpus} GPUs/segment)")
        print(f"  {self.N} frames -> ETA ~{eta:.2f}h  cost ~${cost:.2f}")
        print("──────────────────────────────────────────")
        if not c.confirm:
            try:
                if input("proceed? [y/N] ").strip().lower() not in ("y", "yes"):
                    sys.exit("gated.")
            except EOFError:
                sys.exit("gated (non-interactive; set CONFIRM=1).")

    def run_pass(self):
        c = self.cfg
        jobs = self._jobs()
        print(f"\n══ upscale (coop: {c.gpus} GPUs per segment) — {len(jobs)} segments ══",
              flush=True)
        self.state.start(self.N, time.time())
        for j in jobs:
            try:
                self._coop_segment(j.idx, j.seg, j.frames)
                self.state.done(c.ports[0], j.idx, j.frames, time.time())
            except Exception as e:
                print(f"  seg{j.idx} FAILED: {e}", flush=True)
                self.state.fail(j.idx, str(e)[:200])
        ups = [self.up_dir / f"useg_{j.idx:05d}.mp4" for j in jobs]
        missing = [p.name for p in ups if not p.exists()]
        if missing:
            sys.exit(f"  ABORT: {len(missing)} segments missing (e.g. {missing[:3]}); rerun to resume")
        out = c.source.with_name(c.source.stem + "_4k.mp4")
        print(f"  concat + mux -> {out}", flush=True)
        concat_mux(ups, c.source, out, self.info["audio"])
        print(f"  ✓ {out}", flush=True)


def cmd_status(cfg: Cfg):
    sp = cfg.work / "state.json"
    if sp.exists():
        d = json.loads(sp.read_text())
        tot, dn, st = d.get("total", 0), d.get("done", 0), d.get("started")
        el = (time.time() - st) if st else 0
        rate = dn / el if el > 0 else 0
        eta = (tot - dn) / rate / 3600 if rate > 0 else float("nan")
        print(f"{dn}/{tot} frames ({100*dn/tot if tot else 0:.1f}%)  {el/3600:.2f}h elapsed  "
              f"ETA ~{eta:.2f}h  ({rate:.1f} fps)")
        if d.get("failed"):
            print(f"  FAILED: {len(d['failed'])} -> {d['failed'][:5]}")
    else:
        print(f"no state.json at {sp}")
    now = time.time()
    print("per-GPU:")
    for port in cfg.ports:
        beat = ""
        if sp.exists():
            info = json.loads(sp.read_text()).get("ports", {}).get(str(port))
            if info and info.get("last_ts"):
                beat = f"  seg {info.get('last_seg','?')}  {now-info['last_ts']:.0f}s ago"
        print(f"  :{port}  {'UP ' if health_ok(port) else 'DOWN'}{beat}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    cfg = load_cfg()
    if cmd == "status":
        cmd_status(cfg); return
    for t in ("ffmpeg", "ffprobe"):
        if not shutil.which(t):
            sys.exit(f"{t} not on PATH")
    p = Pipeline(cfg)
    print(f"source {cfg.source.name}  {p.info['w']}x{p.info['h']} @ {p.fps:.3f}fps  {p.N} frames")
    print(f"work   {cfg.work}")
    if cmd == "speedtest":
        p.speedtest()
    elif cmd == "run":
        p.run_pass()
    elif cmd == "all":
        p.speedtest(); p.run_pass(); print("\n✓ done.")
    else:
        sys.exit(f"unknown '{cmd}' — speedtest|run|all|status")


if __name__ == "__main__":
    main()
