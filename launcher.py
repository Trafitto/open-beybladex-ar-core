"""
Launcher GUI: pick features and a few config.py values, then start main.py.

Run: python launcher.py   (or: make gui)
The last used settings are remembered in output/launcher.json.
"""
import json
import queue
import subprocess
import sys
import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk

import config

ROOT = Path(__file__).resolve().parent
SAVE_FILE = ROOT / "output" / "launcher.json"
WEB_DIR = ROOT.parent / "open_beybladex_ar_web"
WEB_PORT = 8080

FLAGS = [
    ("-w", "WebSocket per la web app"),
    ("-p", "Play mode (countdown)"),
    ("-e", "Effetti (scie / impatti)"),
    ("-m", "Microfono per gli impatti"),
    ("-l", "Poca luce"),
    ("-d", "Debug (overlay + tempi)"),
    ("-s", "Salva video"),
    ("-a", "Seleziona arena a mano"),
    ("-c", "Configura arena (zona rossa + rail)"),
]
# config.py values editable from the GUI -- add a name here to expose it.
KNOBS = [
    "CAMERA_INDEX", "PS3EYE_EXPOSURE", "PS3EYE_GAIN", "CONTOUR_THRESHOLD",
    "MATCH_MAX_DISTANCE", "MATCH_IDENTITY_WEIGHT", "KALMAN_MAX_VELOCITY_PX",
    "AUDIO_DEVICE", "AUDIO_PEAK_FACTOR", "AUDIO_MIN_LEVEL", "DEBUG_PRINT",
]


def build_args(flags: dict, video: str, knobs: dict, defaults: dict) -> list:
    """main.py arguments: checked flags, -v if a file is set, --set only for changed values."""
    args = [f for f, _ in FLAGS if flags.get(f)]
    if video.strip():
        args += ["-v", video.strip()]
    for name, value in knobs.items():
        if str(value).strip() != str(defaults[name]):
            args += ["--set", f"{name}={str(value).strip()}"]
    return args


class Launcher:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.proc = None
        self.web_proc = None
        self.lines: queue.Queue = queue.Queue()
        self.defaults = {n: getattr(config, n) for n in KNOBS}
        saved = self._load()

        root.title("Beyblade X Arena - Avvio")
        ttk.Style().theme_use("clam")
        frame = ttk.Frame(root, padding=10)
        frame.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)

        feats = ttk.LabelFrame(frame, text="Funzioni", padding=8)
        feats.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.flags = {}
        for i, (flag, label) in enumerate(FLAGS):
            var = tk.BooleanVar(value=saved.get("flags", {}).get(flag, False))
            ttk.Checkbutton(feats, text=f"{label}  ({flag})", variable=var,
                            command=self._sync_web).grid(row=i, column=0, sticky="w")
            self.flags[flag] = var
        self.serve_web = tk.BooleanVar(value=saved.get("serve_web", False) and WEB_DIR.is_dir())
        ttk.Checkbutton(
            feats, text=f"Server web + browser (:{WEB_PORT})", variable=self.serve_web,
            command=self._sync_web, state="normal" if WEB_DIR.is_dir() else "disabled",
        ).grid(row=len(FLAGS), column=0, sticky="w", pady=(6, 0))

        params = ttk.LabelFrame(frame, text="Parametri (config.py)", padding=8)
        params.grid(row=0, column=1, sticky="nsew")
        params.columnconfigure(1, weight=1)
        self.knobs = {}
        for i, name in enumerate(KNOBS):
            value = saved.get("knobs", {}).get(name, self.defaults[name])
            ttk.Label(params, text=name).grid(row=i, column=0, sticky="w", padx=(0, 6))
            if isinstance(self.defaults[name], bool):
                var = tk.BooleanVar(value=bool(value))
                ttk.Checkbutton(params, variable=var).grid(row=i, column=1, sticky="w")
            else:
                var = tk.StringVar(value=str(value))
                ttk.Entry(params, textvariable=var, width=24).grid(row=i, column=1, sticky="ew")
            self.knobs[name] = var
        ttk.Button(params, text="Valori di config.py", command=self._reset).grid(
            row=len(KNOBS), column=0, columnspan=2, sticky="e", pady=(6, 0))

        src = ttk.Frame(frame)
        src.grid(row=1, column=0, columnspan=2, sticky="ew", pady=8)
        src.columnconfigure(1, weight=1)
        ttk.Label(src, text="Video (vuoto = camera):").grid(row=0, column=0, padx=(0, 6))
        self.video = tk.StringVar(value=saved.get("video", ""))
        ttk.Entry(src, textvariable=self.video).grid(row=0, column=1, sticky="ew")
        ttk.Button(src, text="Sfoglia...", command=self._browse).grid(row=0, column=2, padx=(6, 0))

        buttons = ttk.Frame(frame)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.start_btn = ttk.Button(buttons, text="Avvia", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(buttons, text="Ferma", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=6)

        self.log = tk.Text(frame, height=12, width=90, state="disabled", wrap="word")
        self.log.grid(row=3, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        frame.rowconfigure(3, weight=1)

        self._sync_web()
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(100, self._drain)

    # -- settings --------------------------------------------------------
    def _load(self) -> dict:
        try:
            return json.loads(SAVE_FILE.read_text())
        except (OSError, ValueError):
            return {}

    def _save(self) -> None:
        SAVE_FILE.parent.mkdir(parents=True, exist_ok=True)
        SAVE_FILE.write_text(json.dumps({
            "flags": {f: v.get() for f, v in self.flags.items()},
            "serve_web": self.serve_web.get(),
            "video": self.video.get(),
            "knobs": {n: v.get() for n, v in self.knobs.items()},
        }, indent=2))

    def _reset(self) -> None:
        for name, var in self.knobs.items():
            var.set(self.defaults[name])

    def _sync_web(self) -> None:
        # Play mode and the web app both need the WebSocket feed.
        if self.flags["-p"].get() or self.serve_web.get():
            self.flags["-w"].set(True)

    def _browse(self) -> None:
        path = filedialog.askopenfilename(title="Video", initialdir=ROOT)
        if path:
            self.video.set(path)

    # -- processes -------------------------------------------------------
    def start(self) -> None:
        if self.proc is not None:
            return
        self._save()
        args = build_args(
            {f: v.get() for f, v in self.flags.items()},
            self.video.get(),
            {n: v.get() for n, v in self.knobs.items()},
            self.defaults,
        )
        self._write(f"$ python main.py {' '.join(args)}\n")
        if self.serve_web.get():
            self.web_proc = subprocess.Popen(
                [sys.executable, "-m", "http.server", str(WEB_PORT)], cwd=WEB_DIR,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            self.root.after(500, lambda: webbrowser.open(f"http://localhost:{WEB_PORT}"))
        self.proc = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "main.py"), *args], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")

    def stop(self) -> None:
        for p in (self.proc, self.web_proc):
            if p is not None and p.poll() is None:
                p.terminate()  # main.py exits its loop cleanly on SIGTERM
                self.root.after(3000, lambda p=p: p.poll() is None and p.kill())

    def _pump(self, proc) -> None:
        for line in proc.stdout:
            self.lines.put(line)
        proc.wait()
        self.lines.put(None)  # tracker exited

    def _drain(self) -> None:
        # Tk widgets only from the GUI thread: the pump thread hands lines over a queue.
        while not self.lines.empty():
            line = self.lines.get()
            if line is None:
                self._write(f"[uscito con codice {self.proc.returncode}]\n")
                self.proc = None
                if self.web_proc is not None and self.web_proc.poll() is None:
                    self.web_proc.terminate()
                self.web_proc = None
                self.start_btn.config(state="normal")
                self.stop_btn.config(state="disabled")
            else:
                self._write(line)
        self.root.after(100, self._drain)

    def _write(self, text: str) -> None:
        self.log.config(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.config(state="disabled")

    def _close(self) -> None:
        self.stop()
        for p in (self.proc, self.web_proc):
            if p is not None:
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
