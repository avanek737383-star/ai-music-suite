#!/usr/bin/env python3
import os
import sys
import time
import atexit
import signal
import socket
import qrcode
import threading
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CERT_FILE = Path.home() / ".mkcert" / "localhost.pem"
KEY_FILE = Path.home() / ".mkcert" / "localhost-key.pem"


def has_mkcert():
    return CERT_FILE.exists() and KEY_FILE.exists()


def open_in_safari(url):
    # Open as a TAB in Safari's current window, not a new window.
    # If Safari has no window open, a new window is created for the page.
    safari_app = "/Applications/Safari.app"
    if os.path.exists(safari_app):
        script = (
            "on run argv\n"
            "  set targetURL to item 1 of argv\n"
            '  tell application "Safari"\n'
            "    if (count of windows) > 0 then\n"
            "      tell front window\n"
            "        set current tab to (make new tab with properties {URL:targetURL})\n"
            "      end tell\n"
            "    else\n"
            "      make new document with properties {URL:targetURL}\n"
            "    end if\n"
            "    activate\n"
            "  end tell\n"
            "end run\n"
        )
        try:
            result = subprocess.run(
                ["/usr/bin/osascript", "-e", script, url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            )
            if result.returncode == 0:
                return
        except Exception:
            pass
    subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def open_safari_when_ready(host, port, url, timeout=120.0):
    def _wait():
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    open_in_safari(url)
                    return
            except OSError:
                time.sleep(0.25)
    threading.Thread(target=_wait, daemon=True).start()

def get_tailscale_info():
    ip = "127.0.0.1"
    hostname = socket.gethostname()
    try:
        res = subprocess.run(["tailscale", "ip", "-4"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and res.stdout.strip():
            ip = res.stdout.strip()
    except Exception:
        pass
        
    try:
        res = subprocess.run(["tailscale", "status", "--json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            import json
            data = json.loads(res.stdout)
            dns = data.get("Self", {}).get("DNSName", "").rstrip(".")
            if dns:
                hostname = dns
    except Exception:
        pass

    return ip, hostname

def start_tailscale_serve(local_port=7861, https_port=7860, use_tls=False):
    target = f"https+insecure://127.0.0.1:{local_port}" if use_tls else f"http://127.0.0.1:{local_port}"
    try:
        subprocess.run(
            ["tailscale", "serve", "--bg", f"--https={https_port}", target],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )
    except Exception:
        pass

def stop_tailscale_serve(https_port=7860):
    try:
        subprocess.run(
            ["tailscale", "serve", f"--https={https_port}", "off"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False
        )
    except Exception:
        pass

def print_banner(local_url, tailscale_https_url, direct_ip_url, qr_data):
    cyan = "\033[96m"
    green = "\033[92m"
    yellow = "\033[93m"
    bold = "\033[1m"
    dim = "\033[2m"
    reset = "\033[0m"

    print(f"\n{cyan}{bold}======================================================================{reset}")
    print(f"      {bold}🎵 LOCAL AI MUSIC GENERATOR (TAILNET HTTPS ACTIVE){reset}")
    print(f"{cyan}{bold}======================================================================{reset}")
    print(f" • {bold}Hardware Acceleration:{reset} Apple Silicon Metal (MPS)")
    print(f" • {bold}Generation Engine:{reset}     Multi-segment Arranger with Crossfading")
    print(f" • {bold}Memory Protection:{reset}     6 GiB Metal • Models unloaded after each job")
    print(f"{cyan}----------------------------------------------------------------------{reset}")
    print(f" • {bold}Local URL:{reset}             {green}{local_url}{reset}")
    print(f" • {bold}Tailscale HTTPS URL:{reset}   {green}{tailscale_https_url}{reset}")
    if direct_ip_url != tailscale_https_url:
        print(f" • {bold}Direct Tailscale IP:{reset}   {dim}{direct_ip_url}{reset}")
    print(f"{cyan}----------------------------------------------------------------------{reset}")
    print(f" {yellow}Scan from your phone/tablet on your Tailnet (HTTPS):{reset}\n")

    try:
        qr = qrcode.QRCode(border=1)
        qr.add_data(qr_data)
        qr.print_ascii(invert=True)
    except Exception:
        pass

    print(f"\n{dim}To stop: Press Ctrl+C in this window or close this tab.{reset}")
    print(f"{cyan}{bold}======================================================================{reset}\n")

def main():
    os.chdir(str(BASE_DIR))

    # Auto-load .env if present (e.g., HF_TOKEN for gated models)
    env_file = BASE_DIR / ".env"
    if env_file.exists():
        try:
            for line in env_file.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        except Exception:
            pass

    ts_ip, ts_host = get_tailscale_info()
    use_tls = has_mkcert()
    scheme = "https" if use_tls else "http"

    local_port = int(os.environ.get("PORT", "7861"))
    https_port = int(os.environ.get("TS_PORT", "7860"))
    local_url = f"{scheme}://localhost:{local_port}"

    if "." in ts_host:
        tailscale_https_url = f"https://{ts_host}:{https_port}/"
    else:
        tailscale_https_url = f"{scheme}://{ts_ip}:{local_port}"
    direct_ip_url = f"{scheme}://{ts_ip}:{local_port}"

    # Check if local_port is already bound before loading heavy models or touching Tailscale
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(('127.0.0.1', local_port)) == 0:
            print(f"\n\033[93m⚠️  Port {local_port} is already in use by an active AI Music Generator instance!\033[0m")
            print(f" • Local URL:           {local_url}")
            print(f" • Tailscale HTTPS URL: {tailscale_https_url}")
            print(f" • Direct Tailscale IP: {direct_ip_url}")
            print(f"\n\033[2mTo restart: lsof -ti:{local_port} | xargs kill -9\033[0m\n")
            open_in_safari(local_url)
            return

    # Start Tailscale HTTPS serve proxy
    start_tailscale_serve(local_port=local_port, https_port=https_port, use_tls=use_tls)

    # Register cleanup handlers to turn off Tailscale serve on exit
    cleaned = False
    def cleanup(*args):
        nonlocal cleaned
        if not cleaned:
            cleaned = True
            stop_tailscale_serve(https_port=https_port)

    atexit.register(cleanup)
    signal.signal(signal.SIGINT, lambda s, f: (cleanup(), sys.exit(0)))
    signal.signal(signal.SIGTERM, lambda s, f: (cleanup(), sys.exit(0)))

    # Banner with QR code targeting the Tailscale HTTPS URL
    print_banner(local_url, tailscale_https_url, direct_ip_url, tailscale_https_url)

    # Auto-open local Mac URL in Safari once Gradio is listening
    open_safari_when_ready("127.0.0.1", local_port, local_url)

    # Launch app.py
    try:
        # Import app after banner to keep startup snappy
        import app
        launch_kwargs = dict(
            server_name="0.0.0.0",
            server_port=local_port,
            inbrowser=False,
            theme=app.gr.themes.Soft(primary_hue="purple"),
            css=app.custom_css,
        )
        if use_tls:
            launch_kwargs["ssl_certfile"] = str(CERT_FILE)
            launch_kwargs["ssl_keyfile"] = str(KEY_FILE)
            launch_kwargs["ssl_verify"] = False
        app.demo.launch(**launch_kwargs)
    finally:
        cleanup()

if __name__ == "__main__":
    main()
