#!/usr/bin/env python3
"""ChatLM desktop app: the model runs inside this program and the chat opens in its own window.

    python app/desktop.py      # from the source tree: models/ and the Hugging Face cache
    ChatLM.exe                 # the installed app: models/ next to the .exe

There is no server to start. The chat API listens on a private address on this computer (127.0.0.1),
inside this process, only while the window is open. Chats are kept in the window's own storage under
%LOCALAPPDATA%\\ChatLM, and nothing is sent anywhere else.
"""
import json
import multiprocessing
import os
import socket
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

TITLE = "ChatLM"
FROZEN = getattr(sys, "frozen", False)
APP_DIR = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parents[1]
STATIC = Path(sys._MEIPASS) / "static" if FROZEN else Path(__file__).resolve().parent / "static"
DATA = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ChatLM"
# Fixed, because the window keeps saved chats per address: a new port each launch would hide them.
PORT = 47823
VISION_FOLDER = "SmolVLM-500M-Instruct"

LOADING = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{height:100%;margin:0;display:grid;place-items:center;background:#171719;color:#a3a3aa;
font:14px "Segoe UI Variable Text","Segoe UI",sans-serif;-webkit-user-select:none;user-select:none}
@media (prefers-color-scheme: light){html,body{background:#fff;color:#55555d}}
i{display:block;width:12px;height:12px;margin:0 auto 14px;border-radius:50%;background:currentColor;
animation:b 1.1s ease-in-out infinite}
@keyframes b{0%,100%{transform:scale(.8);opacity:.5}50%{transform:scale(1);opacity:1}}
</style></head><body><div><i></i>Starting ChatLM</div></body></html>"""

FAILED = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{height:100%;margin:0;display:grid;place-items:center;background:#171719;color:#ececee;
font:14px/1.6 "Segoe UI Variable Text","Segoe UI",sans-serif}
@media (prefers-color-scheme: light){html,body{background:#fff;color:#0f0f11}}
div{max-width:460px;padding:24px;text-align:center}b{display:block;font-size:17px;margin-bottom:6px}
small{display:block;margin-top:14px;opacity:.6;word-break:break-all}
</style></head><body><div><b>ChatLM couldn't start</b>{message}<small>Details: {log}</small></div></body></html>"""


def setup_logging():
    """A windowed .exe has no console, and llama.cpp needs real file handles: send output to a log file."""
    DATA.mkdir(parents=True, exist_ok=True)
    if FROZEN or sys.stdout is None:
        log = open(DATA / "chatlm.log", "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = log


def message_box(text: str):
    import ctypes
    ctypes.windll.user32.MessageBoxW(None, text, TITLE, 0x40)


def port_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def chatlm_answers(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
            return "ok" in json.loads(r.read())
    except Exception:  # noqa: BLE001 - anything else on that port is not ChatLM
        return False


def any_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def find_models() -> tuple[str, str | None]:
    """The chat model (persona-tuned first) and the vision model, if it was installed."""
    models = APP_DIR / "models"
    found = sorted(models.glob("chatlm*.gguf"), key=lambda p: ("persona" not in p.name.lower(), p.name))
    if not found:
        raise FileNotFoundError(f"No ChatLM model (.gguf) in {models}. Reinstall ChatLM to restore it.")
    vision = models / VISION_FOLDER
    if (vision / "config.json").exists():
        return str(found[0]), str(vision)
    if not FROZEN:  # running from source: the vision model from the Hugging Face cache, as the server does
        from vision import VISION_MODEL
        return str(found[0]), VISION_MODEL
    return str(found[0]), None  # installed without image understanding


def serve(window, port: int):
    """Loads the model, starts the chat API on 127.0.0.1, then points the window at it."""
    try:
        started = time.time()
        if FROZEN:
            os.environ["HF_HUB_OFFLINE"] = "1"  # everything is on disk: never reach for the network
            os.environ["USE_HUB_KERNELS"] = "0"  # transformers' optional Hub kernels are not bundled
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import uvicorn
        import server
        from vision import Vision

        model, vision_id = find_models()
        print(f"Loading {model}")
        engine = server.Engine(model)
        vision = Vision(vision_id) if vision_id else None
        print(f"Images: {vision_id or 'off'}")
        app = server.create_app(engine, vision, static_dir=STATIC)
        api = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None))
        threading.Thread(target=api.run, daemon=True).start()
        while not api.started:
            if time.time() - started > 120:
                raise TimeoutError("the chat engine did not start within two minutes")
            time.sleep(0.05)
        print(f"Ready on 127.0.0.1:{port} after {time.time() - started:.1f}s")
        window.load_url(f"http://127.0.0.1:{port}/")
    except Exception as exc:  # noqa: BLE001 - show it in the window instead of failing silently
        traceback.print_exc()
        text = str(exc).replace("&", "&amp;").replace("<", "&lt;")
        window.load_html(FAILED.replace("{message}", text).replace("{log}", str(DATA / "chatlm.log")))


def main():
    multiprocessing.freeze_support()
    setup_logging()
    port = PORT
    if not port_free(port):
        if chatlm_answers(port):
            message_box("ChatLM is already open.")
            return
        port = any_free_port()  # something else holds the usual port
    import webview

    webview.settings["ALLOW_DOWNLOADS"] = True  # "Export chats" saves a file
    window = webview.create_window(TITLE, html=LOADING, width=1240, height=820, min_size=(420, 520),
                                   background_color="#171719", text_select=True)
    try:
        webview.start(serve, (window, port), gui="edgechromium", private_mode=False,
                      storage_path=str(DATA / "webview"))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        message_box("ChatLM needs the Microsoft Edge WebView2 Runtime, which comes with Windows 11 and recent "
                    "Windows 10. Install it from microsoft.com/edge/webview2 and open ChatLM again.")
    os._exit(0)  # the window is closed: stop the model and the chat API with it


if __name__ == "__main__":
    main()
