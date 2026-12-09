# -*- coding: utf-8 -*-
"""Serve the simulator on http://localhost (Web Serial needs a secure context: localhost counts) and open it in
Chrome or Edge (Web Serial is Chromium-only). Usage:  python tools/serve.py [port] [--no-browser]"""
import argparse, http.server, os, socket, subprocess, threading, webbrowser
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # 4_시뮬레이션/


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
                      ".urdf": "application/xml", ".stl": "application/octet-stream", ".html": "text/html; charset=utf-8"}

    def __init__(self, *args, model_files=None, **kwargs):
        self.model_files = model_files or {}
        super().__init__(*args, **kwargs)

    def translate_path(self, path):
        model_file = self.model_files.get(urlsplit(path).path)
        return str(model_file) if model_file else super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        if args and str(args[1]) not in ("200", "304"):
            super().log_message(fmt, *args)


def free_port(start):
    for p in range(start, start + 50):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise SystemExit("no free port")


def open_browser(url):
    cands = [os.path.expandvars(p) for p in (
        r"%ProgramFiles%\Google\Chrome\Application\chrome.exe", r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
        r"%LocalAppData%\Google\Chrome\Application\chrome.exe",
        r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe", r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe")]
    for exe in cands:
        if os.path.isfile(exe):
            subprocess.Popen([exe, url])
            return
    webbrowser.open(url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, default=8765, nargs="?")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--panda-model", type=Path, help="UMI third_party/franka directory for the mount preview")
    parser.add_argument("--franka-gripper", type=Path, help="robot_gripper_franka_description package for the mount preview")
    args = parser.parse_args()
    model_files = {}
    if args.panda_model:
        model_files["/panda/chain0.xml"] = args.panda_model / "assets/chain0.xml"
        for i in range(8):
            name = f"link{i}.stl"
            model_files[f"/panda/{name}"] = args.panda_model / "meshes/visual" / name
    if args.franka_gripper:
        urdf = args.franka_gripper / "urdf/robot_gripper_franka.urdf"
        model_files["/franka-gripper/urdf/robot_gripper_franka.urdf"] = urdf
        for mesh in (args.franka_gripper / "meshes").glob("*.stl"):
            model_files[f"/franka-gripper/meshes/{mesh.name}"] = mesh
    missing = [str(path) for path in model_files.values() if not path.is_file()]
    if missing:
        parser.error(f"missing model file: {missing[0]}")

    port = free_port(args.port)
    handler = partial(Handler, directory=ROOT, model_files=model_files)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    page = "mount.html" if args.panda_model else ""
    url = f"http://localhost:{port}/sim/{page}"
    print("simulator:", url, "(Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, open_browser, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
