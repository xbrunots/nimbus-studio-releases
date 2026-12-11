"""Nimbus Bridge: API autenticada na frente do ComfyUI, rodando no Colab.

O app desktop só fala com este processo, pelo endereço do Cloudflare Tunnel.
Ele exige o token do bridge em toda requisição e WebSocket, gerencia os
processos do ComfyUI e do cloudflared e oferece a API de gestão (status, logs,
modelos, custom nodes).

Variáveis de ambiente:
  NIMBUS_BRIDGE_TOKEN   token exigido pelo bridge (obrigatório)
  NIMBUS_COMFY_DIR      pasta do ComfyUI (padrão: ./ComfyUI)
  NIMBUS_TUNNEL_TOKEN   token do túnel da Cloudflare (opcional)
  NIMBUS_QUICK_TUNNEL   "1" para, sem NIMBUS_TUNNEL_TOKEN, abrir um túnel rápido da Cloudflare
                        (https://….trycloudflare.com, sem conta) e avisar o app pelo ntfy.sh
  NIMBUS_NTFY_URL       servidor ntfy (padrão https://ntfy.sh)
  NIMBUS_URL_FILE       onde gravar o endereço público (padrão /content/nimbus_url.txt)
  NIMBUS_OUTPUT_DIR     saídas do ComfyUI (padrão: /content/nimbus-output)
  NIMBUS_STAGING_DIR    disco local onde os downloads de modelos são baixados antes de
                        irem para a pasta de modelos (no Drive) (padrão: /content/nimbus-staging)
  NIMBUS_SHUTDOWN_FLAG  arquivo que o notebook observa para encerrar a sessão
  NIMBUS_BRIDGE_PORT    porta do bridge (padrão 8189)
  NIMBUS_COMFY_PORT     porta do ComfyUI (padrão 8188)
  NIMBUS_SPAWN_COMFY    "0" para não subir o ComfyUI (testes)
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import hashlib
import hmac
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import psutil
import websockets
from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

BRIDGE_VERSION = "1.2.0"

TOKEN = os.environ.get("NIMBUS_BRIDGE_TOKEN", "")
COMFY_DIR = Path(os.environ.get("NIMBUS_COMFY_DIR", "ComfyUI")).resolve()
COMFY_PORT = int(os.environ.get("NIMBUS_COMFY_PORT", "8188"))
BRIDGE_PORT = int(os.environ.get("NIMBUS_BRIDGE_PORT", "8189"))
OUTPUT_DIR = Path(os.environ.get("NIMBUS_OUTPUT_DIR", "/content/nimbus-output"))
STAGING_DIR = Path(os.environ.get("NIMBUS_STAGING_DIR", "/content/nimbus-staging"))
TUNNEL_TOKEN = os.environ.get("NIMBUS_TUNNEL_TOKEN", "")
QUICK_TUNNEL = not TUNNEL_TOKEN and os.environ.get("NIMBUS_QUICK_TUNNEL", "0") == "1"
NTFY_URL = os.environ.get("NIMBUS_NTFY_URL", "https://ntfy.sh").rstrip("/")
URL_FILE = Path(os.environ.get("NIMBUS_URL_FILE", "/content/nimbus_url.txt"))
SHUTDOWN_FLAG = Path(os.environ.get("NIMBUS_SHUTDOWN_FLAG", "/tmp/nimbus-shutdown"))
SPAWN_COMFY = os.environ.get("NIMBUS_SPAWN_COMFY", "1") != "0"
COMFY_URL = f"http://127.0.0.1:{COMFY_PORT}"
STARTED_AT = time.time()

MODEL_FOLDERS = [
    "checkpoints",
    "diffusion_models",
    "unet",
    "loras",
    "vae",
    "text_encoders",
    "clip",
    "clip_vision",
    "controlnet",
    "upscale_models",
    "embeddings",
    "style_models",
    "gligen",
    "hypernetworks",
    "photomaker",
    "vae_approx",
]
MODEL_EXTS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".sft", ".onnx"}


# ---------------------------------------------------------------- logs

class LogHub:
    """Guarda as últimas linhas e distribui as novas para quem está ouvindo."""

    def __init__(self, maxlen: int = 5000) -> None:
        self.lines: collections.deque[dict[str, Any]] = collections.deque(maxlen=maxlen)
        self.subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.seq = 0

    def push(self, source: str, text: str) -> None:
        self.seq += 1
        entry = {"seq": self.seq, "t": time.time(), "source": source, "text": text.rstrip("\n")}
        self.lines.append(entry)
        for q in list(self.subscribers):
            try:
                q.put_nowait(entry)
            except asyncio.QueueFull:
                pass

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=2000)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self.subscribers.discard(q)


logs = LogHub()


# ---------------------------------------------------------------- processos

SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)  # Windows (testes) não tem SIGKILL


# Carregado uma vez aqui: entre o fork e o exec o filho não pode importar nem carregar
# bibliotecas (outra thread pode estar segurando o lock de import e o filho travaria).
_PRCTL = None
if sys.platform.startswith("linux"):
    with contextlib.suppress(Exception):
        import ctypes

        _PRCTL = ctypes.CDLL("libc.so.6", use_errno=True).prctl


def _die_with_parent() -> None:
    """Roda no filho antes do exec: no Linux, o filho recebe SIGTERM se o bridge morrer.
    Sem isso, um ComfyUI órfão de um bridge anterior segura a porta 8188 e o novo
    ComfyUI morre com "Port 8188 is already in use"."""
    if _PRCTL is not None:
        _PRCTL(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def _signal_tree(pid: int, sig: int) -> None:
    """Sinaliza o processo e os filhos dele (os que o ComfyUI abrir). Usa o grupo só
    quando o processo é o líder de um grupo próprio; senão, processo a processo."""
    if hasattr(os, "killpg"):
        try:
            pgid = os.getpgid(pid)
        except ProcessLookupError:
            return
        if pgid == pid and pgid != os.getpgrp():
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, sig)
            return
    with contextlib.suppress(psutil.Error):
        parent = psutil.Process(pid)
        for p in [*parent.children(recursive=True), parent]:
            with contextlib.suppress(psutil.Error):
                p.send_signal(sig) if hasattr(os, "killpg") else (p.kill() if sig != signal.SIGTERM else p.terminate())


def pids_listening(port: int) -> set[int]:
    pids: set[int] = set()
    try:
        for c in psutil.net_connections(kind="tcp"):
            if c.laddr and c.laddr.port == port and c.status == psutil.CONN_LISTEN and c.pid and c.pid != os.getpid():
                pids.add(c.pid)
    except (psutil.Error, OSError):
        pass
    return pids


def port_busy(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


async def free_port(port: int, who: str, timeout: float = 15) -> bool:
    """Encerra quem estiver ouvindo na porta (um ComfyUI antigo) e espera ela liberar."""
    if not port_busy(port):
        return True
    pids = pids_listening(port)
    names = []
    for pid in pids:
        with contextlib.suppress(psutil.Error):
            names.append(f"{psutil.Process(pid).name()} (pid {pid})")
    logs.push("bridge", f"[{who}] a porta {port} está ocupada por {', '.join(names) or 'outro processo'}; encerrando o processo antigo")
    for pid in pids:
        _signal_tree(pid, signal.SIGTERM)
    if not pids and shutil.which("fuser"):
        subprocess.run(["fuser", "-k", f"{port}/tcp"], capture_output=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        await asyncio.sleep(0.5)
        if not port_busy(port):
            return True
    for pid in pids_listening(port):
        _signal_tree(pid, SIGKILL)
    await asyncio.sleep(1)
    if port_busy(port) and shutil.which("fuser"):
        subprocess.run(["fuser", "-k", f"{port}/tcp"], capture_output=True)
        await asyncio.sleep(1)
    ok = not port_busy(port)
    if not ok:
        logs.push("bridge", f"[{who}] não consegui liberar a porta {port}")
    return ok


# Reinício automático: espera crescente entre tentativas e desiste depois de muitas
# quedas seguidas (aí o app mostra "caiu" com o motivo e o botão Reiniciar).
RESTART_BACKOFF = [3, 10, 30, 60, 120]
MAX_AUTO_RESTARTS = 5
CRASH_WINDOW = 15 * 60


class ManagedProcess:
    """Processo filho com stdout/stderr indo para o LogHub, um único dono do ciclo de
    vida (lock) e registro da última saída inesperada."""

    def __init__(
        self,
        name: str,
        argv_factory,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        on_line=None,
        port: int | None = None,
    ):
        self.name = name
        self.argv_factory = argv_factory
        self.cwd = cwd
        self.env = env
        self.on_line = on_line
        self.port = port
        self.proc: asyncio.subprocess.Process | None = None
        self.started_at: float | None = None
        self.restarts = 0
        self._reader: asyncio.Task | None = None
        self.stopping = False
        self.lock = asyncio.Lock()
        self.tail: collections.deque[str] = collections.deque(maxlen=40)
        self.last_exit: dict[str, Any] | None = None
        self.crash_times: list[float] = []
        self.gave_up = False

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def start(self) -> None:
        async with self.lock:
            await self._start()

    async def stop(self, timeout: float = 10) -> None:
        async with self.lock:
            await self._stop(timeout)

    async def restart(self) -> None:
        async with self.lock:
            await self._stop()
            self.restarts += 1
            await self._start()

    async def _start(self) -> None:
        if self.running:
            return
        # Sobras do processo anterior (filhos no mesmo grupo) e quem estiver na porta.
        # O processo antigo já foi recolhido, então mata o grupo pelo id guardado no spawn
        # (start_new_session: o id do grupo é o pid do processo).
        if self.proc is not None and hasattr(os, "killpg"):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.proc.pid, SIGKILL)
        if self.port and not await free_port(self.port, self.name):
            self._record_exit(None, f"a porta {self.port} continua ocupada")
            return
        argv = self.argv_factory()
        logs.push("bridge", f"[{self.name}] iniciando: {' '.join(argv[:3])}…")
        self.stopping = False
        self.tail.clear()
        kwargs: dict[str, Any] = {"start_new_session": True}
        if sys.platform.startswith("linux"):
            kwargs["preexec_fn"] = _die_with_parent
        self.proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(self.cwd) if self.cwd else None,
            env={**os.environ, **(self.env or {})},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            **kwargs,
        )
        self.started_at = time.time()
        self._reader = asyncio.create_task(self._read(self.proc))
        self._waiter = asyncio.create_task(self._wait(self.proc, self._reader))

    def _record_exit(self, code: int | None, reason: str | None = None) -> None:
        now = time.time()
        lines = [line for line in self.tail if line.strip()][-20:]
        if reason:
            lines.append(reason)
        self.last_exit = {"code": code, "at": now, "tail": lines}
        self.crash_times = [t for t in self.crash_times if now - t < CRASH_WINDOW] + [now]
        if len(self.crash_times) > MAX_AUTO_RESTARTS:
            self.gave_up = True
        logs.push("bridge", f"[{self.name}] terminou com código {code}" + (f": {reason}" if reason else ""))

    async def _read(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stdout
        async for raw in proc.stdout:
            text = raw.decode("utf-8", "replace")
            self.tail.append(text.rstrip("\n"))
            logs.push(self.name, text)
            if self.on_line:
                self.on_line(text)

    async def _wait(self, proc: asyncio.subprocess.Process, reader: asyncio.Task) -> None:
        """Registra a saída pelo fim do processo, não pelo fim do stdout: um neto que
        herdou o pipe pode mantê-lo aberto depois que o ComfyUI morreu."""
        code = await proc.wait()
        with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(reader), 2)  # últimas linhas do log
        if not self.stopping and proc is self.proc:
            self._record_exit(code)

    async def _stop(self, timeout: float = 10) -> None:
        if not self.running:
            return
        assert self.proc
        self.stopping = True
        _signal_tree(self.proc.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(self.proc.wait(), timeout)
        except asyncio.TimeoutError:
            _signal_tree(self.proc.pid, SIGKILL)
            await self.proc.wait()

    def restart_due(self, now: float | None = None, give_up: bool = True) -> bool:
        """Caiu sozinho e já passou a espera da tentativa atual. Com give_up=False
        (túnel) nunca desiste, só espera."""
        if self.running or self.stopping or (give_up and self.gave_up) or self.lock.locked() or not self.last_exit:
            return False
        if self.started_at and self.last_exit["at"] < self.started_at:
            return False  # a saída registrada é de antes do processo atual
        now = time.time() if now is None else now
        wait = RESTART_BACKOFF[min(len(self.crash_times), len(RESTART_BACKOFF)) - 1]
        return now - self.last_exit["at"] >= wait

    def state(self, ready: bool) -> str:
        if ready:
            return "ready"
        if self.running:
            return "starting"
        if self.last_exit:
            return "crashed" if self.gave_up else "restarting"
        return "stopped"

    def public(self, ready: bool) -> dict[str, Any]:
        return {
            "running": self.running,
            "ready": ready,
            "state": self.state(ready),
            "restarts": self.restarts,
            "startedAt": self.started_at,
            "lastExit": self.last_exit,
        }


def comfy_argv() -> list[str]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return [
        sys.executable,
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        str(COMFY_PORT),
        "--preview-method",
        "auto",
        "--output-directory",
        str(OUTPUT_DIR),
        "--disable-auto-launch",
    ]


def cloudflared_argv() -> list[str]:
    exe = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    if TUNNEL_TOKEN:
        return [exe, "tunnel", "--no-autoupdate", "run", "--token", TUNNEL_TOKEN]
    # Túnel rápido: não precisa de conta; o endereço muda a cada sessão.
    return [exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{BRIDGE_PORT}"]


# ---------------------------------------------------------------- túnel rápido

QUICK_URL_RE = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)*\.trycloudflare\.com")
PUBLIC_URL: str | None = None
_background: set[asyncio.Task] = set()


def ntfy_topic(token: str) -> str:
    """Tópico do ntfy onde o bridge publica o endereço. Sai do token do bridge,
    então só quem tem o token sabe onde procurar (o app calcula o mesmo)."""
    return hashlib.sha256(f"nimbus:{token}".encode()).hexdigest()[:32]


def signed_message(token: str, url: str) -> str:
    """"<url> <hmac>": o app só aceita endereços assinados com o token do bridge."""
    return f"{url} {hmac.new(token.encode(), url.encode(), hashlib.sha256).hexdigest()}"


def parse_quick_url(line: str) -> str | None:
    m = QUICK_URL_RE.search(line.lower())
    if not m or m.group(0) == "https://api.trycloudflare.com":
        return None
    return m.group(0)


async def publish_url(url: str) -> bool:
    """Avisa o app do endereço novo. Tenta algumas vezes; o endereço também
    aparece no Colab para colar à mão."""
    if not TOKEN:
        return False
    for attempt in range(5):
        try:
            async with httpx.AsyncClient(timeout=10) as c:
                r = await c.post(f"{NTFY_URL}/{ntfy_topic(TOKEN)}", content=signed_message(TOKEN, url).encode())
            if r.status_code < 300:
                logs.push("bridge", "[túnel] endereço enviado ao app")
                return True
            logs.push("bridge", f"[túnel] ntfy respondeu {r.status_code}")
        except httpx.HTTPError as e:
            logs.push("bridge", f"[túnel] falha ao avisar o app: {e}")
        await asyncio.sleep(2 * (attempt + 1))
    return False


def on_tunnel_line(text: str) -> None:
    global PUBLIC_URL
    if not QUICK_TUNNEL:
        return
    url = parse_quick_url(text)
    if not url or url == PUBLIC_URL:
        return
    PUBLIC_URL = url
    logs.push("bridge", f"[túnel] endereço público: {url}")
    with contextlib.suppress(OSError):
        URL_FILE.write_text(url)
    with contextlib.suppress(RuntimeError):
        # Guarda a referência: sem ela o asyncio pode descartar a tarefa no meio.
        task = asyncio.get_running_loop().create_task(publish_url(url))
        _background.add(task)
        task.add_done_callback(_background.discard)


comfy = ManagedProcess("comfyui", comfy_argv, cwd=COMFY_DIR, port=COMFY_PORT)
tunnel = ManagedProcess("cloudflared", cloudflared_argv, on_line=on_tunnel_line)


async def comfy_ready() -> bool:
    try:
        async with httpx.AsyncClient(timeout=2) as c:
            r = await c.get(f"{COMFY_URL}/system_stats")
            return r.status_code == 200
    except httpx.HTTPError:
        return False


async def supervise_once() -> None:
    """Um passo do supervisor (o único que reinicia processos sozinho)."""
    if SHUTDOWN_FLAG.exists():
        return
    # Túnel: sempre tenta de novo (sem ele o app não alcança o Colab), com espera crescente.
    if (TUNNEL_TOKEN or QUICK_TUNNEL) and tunnel.restart_due(give_up=False):
        logs.push("bridge", "[cloudflared] caiu; reiniciando")
        await tunnel.restart()
    if SPAWN_COMFY and comfy.restart_due():
        n = len(comfy.crash_times)
        logs.push("bridge", f"[comfyui] parou sozinho; reiniciando (tentativa {n} de {MAX_AUTO_RESTARTS})")
        await comfy.restart()


async def watchdog() -> None:
    """Reinicia o cloudflared e o ComfyUI quando caem, com espera crescente. Depois de
    muitas quedas seguidas o ComfyUI fica parado e o app mostra "caiu" com o motivo."""
    while True:
        await asyncio.sleep(2)
        try:
            await supervise_once()
        except Exception as e:  # noqa: BLE001 — o supervisor não pode morrer
            logs.push("bridge", f"[supervisor] erro: {e}")


# ---------------------------------------------------------------- app

@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    if not TOKEN:
        logs.push("bridge", "AVISO: NIMBUS_BRIDGE_TOKEN vazio; todas as requisições serão recusadas")
    # Sobras de downloads interrompidos por um bridge anterior (nenhum está ativo agora).
    await asyncio.to_thread(shutil.rmtree, STAGING_DIR, True)
    if SPAWN_COMFY:
        await comfy.start()
    if TUNNEL_TOKEN or QUICK_TUNNEL:
        await tunnel.start()
    dog = asyncio.create_task(watchdog())
    yield
    dog.cancel()
    await comfy.stop()
    await tunnel.stop()


app = FastAPI(title="Nimbus Bridge", version=BRIDGE_VERSION, docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


def _token_ok(given: str | None) -> bool:
    return bool(TOKEN) and given is not None and hmac.compare_digest(given.encode(), TOKEN.encode())


def _extract_token(authorization: str | None, x_token: str | None, query_token: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return x_token or query_token


async def require_token(request: Request) -> None:
    given = _extract_token(
        request.headers.get("authorization"),
        request.headers.get("x-nimbus-token"),
        request.query_params.get("token"),
    )
    if not _token_ok(given):
        raise HTTPException(status_code=401, detail="token do bridge inválido")


async def ws_authorized(ws: WebSocket) -> bool:
    given = _extract_token(ws.headers.get("authorization"), ws.headers.get("x-nimbus-token"), ws.query_params.get("token"))
    if not _token_ok(given):
        await ws.close(code=4401)
        return False
    return True


auth = [Depends(require_token)]


@app.get("/health")
async def health() -> dict[str, Any]:
    """Sem autenticação e sem dados sensíveis: só diz que o bridge está de pé."""
    return {"ok": True, "bridge": BRIDGE_VERSION}


# ---------------------------------------------------------------- /sys

def _gpu() -> dict[str, Any] | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip().splitlines()[0]
        name, used, total, util, temp = [p.strip() for p in out.split(",")]
        return {
            "name": name,
            "vramUsed": int(float(used)) * 1024 * 1024,
            "vramTotal": int(float(total)) * 1024 * 1024,
            "utilization": float(util),
            "temperature": float(temp),
        }
    except Exception:  # noqa: BLE001 — status nunca deve quebrar por causa da GPU
        return None


def _version(pkg: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:  # noqa: BLE001
        return None


def _git_rev(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def _disk(path: str) -> dict[str, int] | None:
    try:
        u = shutil.disk_usage(path)
        return {"used": u.used, "total": u.total, "free": u.free}
    except OSError:
        return None


@app.get("/sys/status", dependencies=auth)
async def sys_status() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    ready = await comfy_ready()
    return {
        "bridge": BRIDGE_VERSION,
        "comfy": comfy.public(ready),
        "tunnel": {"running": tunnel.running, "quick": QUICK_TUNNEL, "url": PUBLIC_URL},
        "gpu": await asyncio.to_thread(_gpu),
        "ram": {"used": vm.total - vm.available, "total": vm.total},
        "disk": _disk("/content" if Path("/content").exists() else "/"),
        "drive": _disk("/content/drive/MyDrive") if Path("/content/drive/MyDrive").exists() else None,
        "sessionStartedAt": STARTED_AT,
        "uptime": time.time() - STARTED_AT,
        "versions": {
            "python": platform.python_version(),
            "torch": _version("torch"),
            "comfyui": _git_rev(COMFY_DIR),
        },
    }


@app.websocket("/sys/logs")
async def sys_logs(ws: WebSocket, backlog: int = Query(500, ge=0, le=5000)) -> None:
    if not await ws_authorized(ws):
        return
    await ws.accept()
    q = logs.subscribe()
    try:
        for entry in list(logs.lines)[-backlog:] if backlog else []:
            await ws.send_text(json.dumps(entry))
        while True:
            entry = await q.get()
            await ws.send_text(json.dumps(entry))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        logs.unsubscribe(q)


@app.post("/sys/restart", dependencies=auth)
async def sys_restart() -> dict[str, Any]:
    # Pedido do usuário: zera as tentativas automáticas.
    comfy.gave_up = False
    comfy.crash_times = []
    await comfy.restart()
    return {"ok": True, "restarts": comfy.restarts}


@app.post("/sys/shutdown", dependencies=auth)
async def sys_shutdown() -> dict[str, Any]:
    """Para o ComfyUI e avisa o notebook, que encerra a sessão do Colab."""
    logs.push("bridge", "Encerramento pedido pelo app")
    SHUTDOWN_FLAG.parent.mkdir(parents=True, exist_ok=True)
    SHUTDOWN_FLAG.write_text(str(time.time()))
    asyncio.create_task(comfy.stop())
    return {"ok": True}


# ---------------------------------------------------------------- /comfy (proxy)

HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "authorization",
    "x-nimbus-token",
    "content-length",
    "content-encoding",
}

_proxy_client: httpx.AsyncClient | None = None


def proxy_client() -> httpx.AsyncClient:
    global _proxy_client
    if _proxy_client is None:
        _proxy_client = httpx.AsyncClient(base_url=COMFY_URL, timeout=httpx.Timeout(600, connect=5))
    return _proxy_client


@app.websocket("/comfy/ws")
async def comfy_ws(ws: WebSocket) -> None:
    """WebSocket do ComfyUI (progresso e previews binários), dos dois lados."""
    if not await ws_authorized(ws):
        return
    await ws.accept()
    client_id = ws.query_params.get("clientId") or uuid.uuid4().hex
    try:
        async with websockets.connect(f"ws://127.0.0.1:{COMFY_PORT}/ws?clientId={client_id}", max_size=None) as upstream:

            async def down() -> None:
                async for msg in upstream:
                    if isinstance(msg, bytes):
                        await ws.send_bytes(msg)
                    else:
                        await ws.send_text(msg)

            async def up() -> None:
                while True:
                    m = await ws.receive()
                    if m["type"] == "websocket.disconnect":
                        return
                    if m.get("text") is not None:
                        await upstream.send(m["text"])
                    elif m.get("bytes") is not None:
                        await upstream.send(m["bytes"])

            tasks = [asyncio.create_task(down()), asyncio.create_task(up())]
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
    except (OSError, websockets.WebSocketException):
        await ws.close(code=1011)
    except WebSocketDisconnect:
        pass


@app.api_route("/comfy/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], dependencies=auth)
async def comfy_proxy(path: str, request: Request):
    params = [(k, v) for k, v in request.query_params.multi_items() if k != "token"]
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    try:
        upstream_req = proxy_client().build_request(
            request.method, f"/{path}", params=params, headers=headers, content=request.stream()
        )
        upstream = await proxy_client().send(upstream_req, stream=True)
    except httpx.ConnectError:
        return JSONResponse({"detail": "ComfyUI não está respondendo"}, status_code=503)
    out_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
    return StreamingResponse(
        upstream.aiter_raw(),
        status_code=upstream.status_code,
        headers=out_headers,
        background=_close_later(upstream),
    )


def _close_later(resp: httpx.Response):
    from starlette.background import BackgroundTask

    return BackgroundTask(resp.aclose)


# ---------------------------------------------------------------- /models

def models_root() -> Path:
    return COMFY_DIR / "models"


def safe_join(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if p != root.resolve() and root.resolve() not in p.parents:
        raise HTTPException(400, "caminho fora da pasta de modelos")
    return p


@app.get("/models", dependencies=auth)
async def list_models() -> dict[str, Any]:
    root = models_root()

    def scan() -> list[dict[str, Any]]:
        items = []
        if not root.exists():
            return items
        for folder in sorted({*MODEL_FOLDERS, *(d.name for d in root.iterdir() if d.is_dir())}):
            base = root / folder
            if not base.is_dir():
                continue
            for f in base.rglob("*"):
                if f.is_file() and f.suffix.lower() in MODEL_EXTS:
                    st = f.stat()
                    items.append(
                        {
                            "folder": folder,
                            "name": f.relative_to(base).as_posix(),
                            "path": f.relative_to(root).as_posix(),
                            "size": st.st_size,
                            "modified": st.st_mtime,
                        }
                    )
        return items

    models = await asyncio.to_thread(scan)
    return {"folders": MODEL_FOLDERS, "models": models, "totalSize": sum(m["size"] for m in models)}


@app.delete("/models", dependencies=auth)
async def delete_model(path: str) -> dict[str, Any]:
    p = safe_join(models_root(), path)
    if not p.is_file():
        raise HTTPException(404, "modelo não encontrado")
    await asyncio.to_thread(p.unlink)
    logs.push("bridge", f"Modelo apagado: {path}")
    return {"ok": True}


class MoveBody(BaseModel):
    path: str
    folder: str


@app.post("/models/move", dependencies=auth)
async def move_model(body: MoveBody) -> dict[str, Any]:
    src = safe_join(models_root(), body.path)
    dst_dir = safe_join(models_root(), body.folder)
    if not src.is_file():
        raise HTTPException(404, "modelo não encontrado")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    await asyncio.to_thread(shutil.move, str(src), str(dst))
    # A pasta de modelos pode ser um link para o Drive: compara pelo caminho real.
    return {"ok": True, "path": str(dst.relative_to(models_root().resolve()))}


@dataclass
class Download:
    id: str
    url: str
    folder: str
    filename: str | None
    status: str = "queued"  # queued | downloading | done | error | cancelled
    total: int = 0
    done: int = 0
    speed: float = 0
    error: str | None = None
    started: float = field(default_factory=time.time)
    saving: bool = False  # baixado; gravando na pasta de modelos (Drive)
    task: asyncio.Task | None = None
    proc: asyncio.subprocess.Process | None = None

    def public(self) -> dict[str, Any]:
        return {
            k: getattr(self, k)
            for k in ("id", "url", "folder", "filename", "status", "total", "done", "speed", "error", "started", "saving")
        }


downloads: dict[str, Download] = {}


class DownloadBody(BaseModel):
    url: str
    folder: str
    filename: str | None = None
    # Ex.: {"Authorization": "Bearer <token do Civitai/HF>"} para modelos fechados
    headers: dict[str, str] | None = None


def _filename_from_headers(cd: str | None) -> str | None:
    if not cd:
        return None
    for part in cd.split(";"):
        part = part.strip()
        if part.lower().startswith("filename*="):
            return part.split("''", 1)[-1].strip('"')
        if part.lower().startswith("filename="):
            return part.split("=", 1)[1].strip('"')
    return None


def safe_filename(name: str | None) -> str:
    """Nome vindo do servidor remoto: sem pastas, sem "..", sem vazio."""
    base = Path((name or "").replace("\\", "/")).name.strip()
    if not base or base in (".", ".."):
        raise RuntimeError("o servidor não informou um nome de arquivo válido")
    return base


def commit_file(src: Path, dest: Path) -> None:
    """Leva o arquivo baixado no disco local para a pasta de modelos (no Drive).
    Copia para um ".nimbus-part" e só então renomeia: se a sessão cair no meio,
    não fica um modelo pela metade com o nome certo."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dest)  # mesmo disco
        return
    except OSError:
        pass
    part = dest.with_name(dest.name + ".nimbus-part")
    try:
        with src.open("rb") as fi, part.open("wb") as fo:
            shutil.copyfileobj(fi, fo, 16 << 20)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)  # Drive cheio ou erro de E/S: não deixa lixo
        raise
    src.unlink(missing_ok=True)


async def _run_download(d: Download, headers: dict[str, str]) -> None:
    dest_dir = safe_join(models_root(), d.folder)
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Baixa no disco local da VM (rápido e sem escrita aleatória no Drive) e só no fim
    # grava na pasta de modelos, que fica no Drive e sobrevive à próxima sessão.
    stage = STAGING_DIR / d.id
    stage.mkdir(parents=True, exist_ok=True)
    d.status = "downloading"
    try:
        aria = shutil.which("aria2c")
        if aria:
            await _download_aria2(d, aria, stage, headers)
        else:
            await _download_httpx(d, stage, headers)
        if d.status != "cancelled":
            d.saving = True
            logs.push("bridge", f"Gravando no Drive: {d.folder}/{d.filename}")
            await asyncio.to_thread(commit_file, stage / d.filename, dest_dir / d.filename)
            d.saving = False
            d.status = "done"
            logs.push("bridge", f"Download concluído: {d.folder}/{d.filename}")
    except asyncio.CancelledError:
        d.status = "cancelled"
    except Exception as e:  # noqa: BLE001
        d.status = "error"
        d.error = str(e)
        logs.push("bridge", f"Download falhou ({d.url}): {e}")
    finally:
        d.saving = False
        await asyncio.to_thread(shutil.rmtree, stage, True)


async def _resolve(d: Download, headers: dict[str, str]) -> tuple[str, int]:
    """Segue redirecionamentos para achar o nome do arquivo e o tamanho."""
    async with httpx.AsyncClient(follow_redirects=True, timeout=30) as c:
        async with c.stream("GET", d.url, headers=headers) as r:
            r.raise_for_status()
            name = d.filename or _filename_from_headers(r.headers.get("content-disposition")) or Path(r.url.path).name
            return safe_filename(name), int(r.headers.get("content-length") or 0)


async def _download_aria2(d: Download, aria: str, dest_dir: Path, headers: dict[str, str]) -> None:
    d.filename, d.total = await _resolve(d, headers)
    argv = [
        aria,
        "--console-log-level=warn",
        "--summary-interval=1",
        "--show-console-readout=false",
        "-x16",
        "-s16",
        "-k1M",
        "--continue=true",
        "--allow-overwrite=true",
        "--auto-file-renaming=false",
        "--file-allocation=falloc",
        "-d",
        str(dest_dir),
        "-o",
        d.filename,
    ]
    for k, v in headers.items():
        argv += ["--header", f"{k}: {v}"]
    argv.append(d.url)
    d.proc = await asyncio.create_subprocess_exec(*argv, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    target = dest_dir / d.filename
    last, last_t = 0, time.time()
    while d.proc.returncode is None:
        try:
            await asyncio.wait_for(d.proc.wait(), 1)
        except asyncio.TimeoutError:
            pass
        size = target.stat().st_size if target.exists() else 0
        now = time.time()
        d.speed = max(0.0, (size - last) / max(now - last_t, 1e-6))
        d.done, last, last_t = size, size, now
    if d.proc.returncode != 0 and d.status != "cancelled":
        err = (await d.proc.stderr.read()).decode("utf-8", "replace") if d.proc.stderr else ""
        raise RuntimeError(err.strip().splitlines()[-1] if err.strip() else f"aria2c saiu com {d.proc.returncode}")
    d.done = d.total or d.done


async def _download_httpx(d: Download, dest_dir: Path, headers: dict[str, str]) -> None:
    async with httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(60, connect=15)) as c:
        async with c.stream("GET", d.url, headers=headers) as r:
            r.raise_for_status()
            d.filename = safe_filename(d.filename or _filename_from_headers(r.headers.get("content-disposition")) or Path(r.url.path).name)
            d.total = int(r.headers.get("content-length") or 0)
            tmp = dest_dir / (d.filename + ".part")
            last_t, last = time.time(), 0
            with tmp.open("wb") as f:
                async for chunk in r.aiter_bytes(1 << 20):
                    f.write(chunk)
                    d.done += len(chunk)
                    now = time.time()
                    if now - last_t >= 1:
                        d.speed = (d.done - last) / (now - last_t)
                        last, last_t = d.done, now
            tmp.replace(dest_dir / d.filename)


@app.post("/models/download", dependencies=auth)
async def start_download(body: DownloadBody) -> dict[str, Any]:
    if not body.url.startswith(("http://", "https://")):
        raise HTTPException(400, "URL inválida")
    safe_join(models_root(), body.folder)
    d = Download(id=uuid.uuid4().hex[:12], url=body.url, folder=body.folder, filename=body.filename)
    downloads[d.id] = d
    d.task = asyncio.create_task(_run_download(d, body.headers or {}))
    logs.push("bridge", f"Download iniciado em {body.folder}: {body.url}")
    return d.public()


@app.get("/models/downloads", dependencies=auth)
async def list_downloads() -> list[dict[str, Any]]:
    return [d.public() for d in sorted(downloads.values(), key=lambda x: -x.started)]


@app.delete("/models/downloads/{did}", dependencies=auth)
async def cancel_download(did: str) -> dict[str, Any]:
    d = downloads.get(did)
    if not d:
        raise HTTPException(404, "download não encontrado")
    if d.saving:
        raise HTTPException(409, "o modelo já foi baixado e está sendo gravado no Drive; espere terminar e apague se não quiser")
    if d.status in ("queued", "downloading"):
        d.status = "cancelled"
        if d.proc and d.proc.returncode is None:
            d.proc.terminate()
        if d.task:
            d.task.cancel()
    else:
        downloads.pop(did, None)
    return {"ok": True}


# ---------------------------------------------------------------- /nodes

def nodes_root() -> Path:
    return COMFY_DIR / "custom_nodes"


async def _run(argv: list[str], cwd: Path | None = None, source: str = "nodes") -> int:
    proc = await asyncio.create_subprocess_exec(
        *argv, cwd=str(cwd) if cwd else None, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT
    )
    assert proc.stdout
    async for raw in proc.stdout:
        logs.push(source, raw.decode("utf-8", "replace"))
    return await proc.wait()


def _node_info(d: Path) -> dict[str, Any]:
    def git(*a: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(d), *a], capture_output=True, text=True, timeout=5)
            return r.stdout.strip() or None
        except Exception:  # noqa: BLE001
            return None

    return {
        "name": d.name,
        "enabled": not d.name.endswith(".disabled"),
        "url": git("config", "--get", "remote.origin.url"),
        "commit": git("rev-parse", "--short", "HEAD"),
        "updated": git("log", "-1", "--format=%cI"),
    }


@app.get("/nodes", dependencies=auth)
async def list_nodes() -> list[dict[str, Any]]:
    root = nodes_root()
    if not root.exists():
        return []
    dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and not d.name.startswith((".", "__"))]
    return await asyncio.to_thread(lambda: [_node_info(d) for d in dirs])


class NodeInstall(BaseModel):
    url: str


node_jobs: dict[str, dict[str, Any]] = {}


async def _pip_requirements(d: Path) -> None:
    req = d / "requirements.txt"
    if req.exists():
        await _run([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)])


async def _node_job(job_id: str, coro) -> None:
    node_jobs[job_id]["status"] = "running"
    try:
        await coro
        node_jobs[job_id]["status"] = "done"
    except Exception as e:  # noqa: BLE001
        node_jobs[job_id].update(status="error", error=str(e))
        logs.push("nodes", f"Falhou: {e}")


@app.post("/nodes/install", dependencies=auth)
async def install_node(body: NodeInstall) -> dict[str, Any]:
    url = body.url.strip()
    if not url.startswith("https://"):
        raise HTTPException(400, "use a URL https do repositório git")
    name = url.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    target = nodes_root() / name
    if target.exists():
        raise HTTPException(409, f"{name} já está instalado")

    async def go() -> None:
        code = await _run(["git", "clone", "--depth", "1", url, str(target)])
        if code != 0:
            raise RuntimeError(f"git clone saiu com {code}")
        await _pip_requirements(target)

    job_id = uuid.uuid4().hex[:12]
    node_jobs[job_id] = {"id": job_id, "action": "install", "name": name, "status": "queued", "restartRequired": True}
    asyncio.create_task(_node_job(job_id, go()))
    return node_jobs[job_id]


@app.post("/nodes/{name}/update", dependencies=auth)
async def update_node(name: str) -> dict[str, Any]:
    d = safe_join(nodes_root(), name)
    if not (d / ".git").exists():
        raise HTTPException(404, "node não encontrado ou não é um repositório git")

    async def go() -> None:
        code = await _run(["git", "-C", str(d), "pull", "--ff-only"])
        if code != 0:
            raise RuntimeError(f"git pull saiu com {code}")
        await _pip_requirements(d)

    job_id = uuid.uuid4().hex[:12]
    node_jobs[job_id] = {"id": job_id, "action": "update", "name": name, "status": "queued", "restartRequired": True}
    asyncio.create_task(_node_job(job_id, go()))
    return node_jobs[job_id]


@app.post("/nodes/{name}/toggle", dependencies=auth)
async def toggle_node(name: str) -> dict[str, Any]:
    """Liga/desliga renomeando a pasta (o ComfyUI ignora pastas *.disabled)."""
    d = safe_join(nodes_root(), name)
    if not d.is_dir() or d == nodes_root().resolve():
        raise HTTPException(404, "node não encontrado")
    new = d.with_name(d.name.removesuffix(".disabled")) if d.name.endswith(".disabled") else d.with_name(d.name + ".disabled")
    if new.exists():
        raise HTTPException(409, f"já existe {new.name}")
    await asyncio.to_thread(d.rename, new)
    logs.push("nodes", f"{'Ativado' if not new.name.endswith('.disabled') else 'Desativado'}: {new.name}")
    return {"ok": True, "name": new.name, "enabled": not new.name.endswith(".disabled"), "restartRequired": True}


@app.delete("/nodes/{name}", dependencies=auth)
async def remove_node(name: str) -> dict[str, Any]:
    d = safe_join(nodes_root(), name)
    if not d.is_dir() or d == nodes_root().resolve():
        raise HTTPException(404, "node não encontrado")
    await asyncio.to_thread(shutil.rmtree, d)
    logs.push("nodes", f"Removido: {name}")
    return {"ok": True, "restartRequired": True}


@app.get("/nodes/jobs", dependencies=auth)
async def list_node_jobs() -> list[dict[str, Any]]:
    return list(node_jobs.values())


# ---------------------------------------------------------------- main

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=BRIDGE_PORT, log_level="warning", ws_max_size=64 * 1024 * 1024)
