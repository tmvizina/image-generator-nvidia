#!/usr/bin/env python3
r"""
seedvr2_pod.py — LOCAL orchestrator for SeedVR2 1080p->4K on a rented GPU pod.

You rent + start (and later tear down) the pod yourself on RunPod / Vast / Lambda.
This script does everything in between, over plain ssh/scp:

  1. provision   upload + run provision_pod.sh  (bare CUDA pod -> ComfyUI + the
                 VHS & SeedVR2 nodes + the requested model + VAE, ComfyUI started)
  2. upload      push the source video(s) + seedvr2_runner.py + the graph
  3. run         run seedvr2_runner.py on the pod (against its local ComfyUI),
                 streaming its log back to your terminal
  4. download    pull ONLY the finished 4K mp4(s) + the manifest, and VERIFY each
                 file's sha256 against the manifest
  5. signal      Windows toast + a loud terminal banner + a local DONE_*.txt
                 manifest, then state plainly that the pod is SAFE TO TEAR DOWN

Only the small source video(s) go up and the small 4K result(s) come down — the
huge exploded PNG frames never leave the pod. Idempotent: re-run after a dropped
pod and provisioning is skipped, finished videos/chunks are skipped, and already
-downloaded+verified outputs are skipped.

Connection comes from --env pod.env (KEY=VALUE) or the --host/--port/--user/--key
flags. ssh.exe + scp.exe ship with Windows 10/11 (OpenSSH client).

  python seedvr2_pod.py clip.mp4 --model 3b --env pod.env
  python seedvr2_pod.py ./clips --folder --model 7b --precision fp8 --env pod.env
"""
from __future__ import annotations

# Force UTF-8 so status glyphs don't crash a non-UTF-8 (cp1252) console.
import sys as _utf8_console_guard
for _s in (_utf8_console_guard.stdout, _utf8_console_guard.stderr):
    try:
        _s.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
GRAPH = SCRIPT_DIR / "workflows" / "video_upscale_seedvr2.api.json"
PROVISION = SCRIPT_DIR / "provision_pod.sh"
RUNNER = SCRIPT_DIR / "seedvr2_runner.py"
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v")


# ----------------------------------------------------------------------------- config
def load_env(path: Path) -> dict:
    cfg = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        cfg[k.strip()] = v.strip().strip('"').strip("'")
    return cfg


class Pod:
    def __init__(self, host, port, user, key, root, dry):
        self.host, self.port, self.user = host, str(port), user
        self.key, self.root, self.dry = key, root.rstrip("/"), dry

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"

    def _base(self, scp=False) -> list[str]:
        c = ["scp" if scp else "ssh",
             "-o", "StrictHostKeyChecking=accept-new",
             "-o", "ServerAliveInterval=30"]
        if self.key:
            c += ["-i", self.key]
        c += (["-P", self.port] if scp else ["-p", self.port])
        return c

    def run(self, remote_cmd: str, stream=False) -> int:
        cmd = self._base() + [self.target, remote_cmd]
        if self.dry:
            print("DRY ssh:", " ".join(shlex.quote(x) for x in cmd)); return 0
        if not stream:
            return subprocess.run(cmd).returncode
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            print("   pod| " + line.rstrip())
        return p.wait()

    def capture(self, remote_cmd: str) -> str:
        cmd = self._base() + [self.target, remote_cmd]
        if self.dry:
            print("DRY ssh(capture):", " ".join(shlex.quote(x) for x in cmd)); return ""
        return subprocess.run(cmd, capture_output=True, text=True).stdout

    def push(self, local: Path, remote_rel: str):
        dst = f"{self.target}:{self.root}/{remote_rel}"
        cmd = self._base(scp=True) + [str(local), dst]
        if self.dry:
            print("DRY scp ->:", " ".join(shlex.quote(x) for x in cmd)); return
        subprocess.run(cmd, check=True)

    def pull(self, remote_rel: str, local: Path):
        src = f"{self.target}:{self.root}/{remote_rel}"
        local.parent.mkdir(parents=True, exist_ok=True)
        cmd = self._base(scp=True) + [src, str(local)]
        if self.dry:
            print("DRY scp <-:", " ".join(shlex.quote(x) for x in cmd)); return
        subprocess.run(cmd, check=True)


# ----------------------------------------------------------------------------- signalling
def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def toast(title: str, msg: str):
    """Best-effort Windows desktop notification; never fatal."""
    ps = (
        f"try {{ Import-Module BurntToast -ErrorAction Stop; "
        f"New-BurntToastNotification -Text '{title}','{msg}' }} catch {{ "
        f"Add-Type -AssemblyName System.Windows.Forms; "
        f"[System.Windows.Forms.MessageBox]::Show('{msg}','{title}') | Out-Null }}"
    )
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       timeout=20, capture_output=True)
    except Exception:
        pass


def banner(lines: list[str]):
    width = max(len(x) for x in lines) + 4
    bar = "=" * width
    print("\a\n" + bar)
    for x in lines:
        print("  " + x)
    print(bar + "\n")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Run SeedVR2 4K upscale on a rented pod")
    ap.add_argument("input", type=Path, help="source video (single) or folder (--folder)")
    ap.add_argument("--folder", action="store_true", help="treat input as a folder of videos")
    ap.add_argument("--out-dir", type=Path, help="local download dir (default <input>_4k_out)")

    ap.add_argument("--model", choices=["3b", "7b"], default="3b")
    ap.add_argument("--precision", choices=["fp16", "fp8"], default="fp16")
    ap.add_argument("--resolution", type=int, default=2160)
    ap.add_argument("--batch-size", type=int, default=33)
    ap.add_argument("--chunk-size", type=int, default=200)
    ap.add_argument("--blocks-to-swap", type=int, default=0)
    ap.add_argument("--preview-seconds", type=float, default=None)

    ap.add_argument("--env", type=Path, help="pod.env file with POD_HOST/PORT/USER/KEY/REMOTE_ROOT")
    ap.add_argument("--host"); ap.add_argument("--port", default="22")
    ap.add_argument("--user", default="root"); ap.add_argument("--key")
    ap.add_argument("--remote-root", default="seedvr2_job")
    ap.add_argument("--skip-provision", action="store_true")
    ap.add_argument("--no-toast", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the ssh/scp plan, do nothing")
    args = ap.parse_args()

    cfg = load_env(args.env) if args.env else {}
    host = args.host or cfg.get("POD_HOST")
    port = args.port if args.host else cfg.get("POD_PORT", args.port)
    user = args.user if args.host else cfg.get("POD_USER", args.user)
    key = args.key or cfg.get("POD_KEY")
    root = cfg.get("REMOTE_ROOT", args.remote_root)
    if not host:
        sys.exit("no pod host — pass --host or --env pod.env with POD_HOST=")
    if not args.input.exists():
        sys.exit(f"no such input: {args.input}")

    pod = Pod(host, port, user, key, root, args.dry_run)
    is_folder = args.folder or args.input.is_dir()
    out_dir = args.out_dir or args.input.with_name(args.input.stem + "_4k_out")

    if is_folder:
        srcs = sorted(p for p in args.input.iterdir()
                      if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
        if not srcs:
            sys.exit(f"no videos in {args.input}")
    else:
        srcs = [args.input]
    print(f"pod   : {pod.target}:{port}  root={root}")
    print(f"job   : {len(srcs)} video(s)  model={args.model}/{args.precision}  "
          f"res={args.resolution} batch={args.batch_size} chunk={args.chunk_size}")
    print(f"out   : {out_dir}")

    # 1) layout + provision -----------------------------------------------------
    pod.run(f"mkdir -p {root}/workflows {root}/in {root}/out")
    pod.push(RUNNER, "seedvr2_runner.py")
    pod.push(GRAPH, "workflows/video_upscale_seedvr2.api.json")
    pod.push(PROVISION, "provision_pod.sh")
    if not args.skip_provision:
        print("\n== provisioning pod (install/download is skipped if already done) ==")
        rc = pod.run(f"bash {root}/provision_pod.sh {args.model} {args.precision}", stream=True)
        if rc != 0:
            sys.exit(f"provisioning failed (rc={rc}) — pod NOT torn down, inspect it")

    # 2) upload sources ---------------------------------------------------------
    print("\n== uploading source(s) ==")
    for s in srcs:
        pod.push(s, f"in/{s.name}")

    # 3) run the on-pod driver --------------------------------------------------
    common = (f"--model {args.model} --precision {args.precision} "
              f"--resolution {args.resolution} --batch-size {args.batch_size} "
              f"--chunk-size {args.chunk_size} --blocks-to-swap {args.blocks_to_swap} "
              f"--manifest {root}/out/manifest.json --preflight")
    if args.preview_seconds:
        common += f" --preview-seconds {args.preview_seconds}"
    if is_folder:
        runner_cmd = (f"python3 {root}/seedvr2_runner.py --input-dir {root}/in "
                      f"--output-dir {root}/out {common}")
    else:
        stem = srcs[0].stem
        runner_cmd = (f"python3 {root}/seedvr2_runner.py {root}/in/{srcs[0].name} "
                      f"-o {root}/out/{stem}_4k.mp4 {common}")
    print("\n== running SeedVR2 on the pod (live log) ==")
    rc = pod.run(runner_cmd, stream=True)
    if rc != 0:
        sys.exit(f"on-pod run failed (rc={rc}) — pod NOT torn down, inspect {root}/out")

    if args.dry_run:
        print("\n(dry-run: skipping download/verify/signal)"); return

    # 4) download + verify ------------------------------------------------------
    print("\n== downloading + verifying outputs ==")
    out_dir.mkdir(parents=True, exist_ok=True)
    man_local = out_dir / "manifest.json"
    pod.pull("out/manifest.json", man_local)
    manifest = json.loads(man_local.read_text())
    verified, bad = [], []
    for o in manifest["outputs"]:
        name = o["output"]
        dest = out_dir / name
        need = not (dest.exists() and sha256(dest) == o["sha256"])
        if need:
            pod.pull(f"out/{name}", dest)
        got = sha256(dest)
        ok = got == o["sha256"]
        (verified if ok else bad).append(name)
        print(f"   {'OK ' if ok else 'BAD'} {name}  {dest.stat().st_size/1e6:.1f} MB"
              + ("" if ok else "  <-- checksum mismatch!"))

    # 5) signal -----------------------------------------------------------------
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    done = out_dir / f"DONE_{stamp}.txt"
    lines = [
        f"SeedVR2 {args.model}/{args.precision} upscale complete",
        f"when     : {datetime.now().isoformat(timespec='seconds')}",
        f"pod      : {pod.target}:{port}",
        f"outputs  : {len(verified)} verified, {len(bad)} bad",
        f"download : {out_dir.resolve()}",
        f"elapsed  : {manifest.get('elapsed_min', '?')} min (compute on pod)",
        "",
        "verified files:",
        *[f"  {n}" for n in verified],
    ]
    if bad:
        lines += ["", "FAILED checksum (re-pull before tearing down):", *[f"  {n}" for n in bad]]
    done.write_text("\n".join(lines) + "\n")

    if bad:
        banner(["SeedVR2 job finished WITH ERRORS",
                f"{len(bad)} file(s) failed checksum — see {done.name}",
                "DO NOT tear down the pod yet."])
        if not args.no_toast:
            toast("SeedVR2 upscale: ERRORS", f"{len(bad)} bad file(s) — keep the pod up")
        sys.exit(1)

    banner([f"SeedVR2 {args.model}/{args.precision} upscale COMPLETE",
            f"{len(verified)} file(s) downloaded + checksum-verified",
            f"saved to: {out_dir.resolve()}",
            f"manifest: {done.name}",
            ">>> ALL FILES DOWNLOADED — POD IS SAFE TO TEAR DOWN <<<"])
    if not args.no_toast:
        toast("SeedVR2 upscale COMPLETE",
              f"{len(verified)} file(s) saved. Pod is safe to tear down.")


if __name__ == "__main__":
    main()
