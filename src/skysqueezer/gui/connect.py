"""The app on your computer: the interface, with one tab per server (work done there over SSH) and "This computer".

Served on 127.0.0.1 of your computer. A bar of tabs on top: one per SSH connection, "This computer" and "+" for the
connect form. Every tab is this same interface (always the version you are running) bound to a backend: the
server's agent over SSH, or this computer. Nothing is stored on your computer except the list of remembered
servers (no passwords). Closing the browser tab quits the app (the browser asks first); download jobs are
separate processes and keep running, here or on the servers, and show up again in Jobs next time.
"""

import asyncio
import importlib
import secrets
import socket
import sys
import threading
import time

import asyncssh
from nicegui import Client, app, run, ui

from .. import __version__, applog, backend, remote, sshconfig, update
from . import logo, tour
from .messages import display_version
from .theme import apply_theme

# one user, one app: the open connections outlive page reloads
STATE: dict = {"sessions": {}, "local": False, "active": "new", "pages": set(), "seq": 0}
RECONNECT_S = 30.0  # NiceGUI pings the page every 0.8x and gives up after 0.4x this: a busy app (a long plan in
# another thread holds the GIL) must not drop the page. Its default, 3 s, drops it after a 2 s stall.
QUIT_GRACE = 8.0  # seconds without any open page before the app quits (a reload reconnects well within this)
# the browser's own "Leave page?" prompt; app-initiated navigation sets window.edhQuiet first
LEAVE_JS = """<script>
window.addEventListener('beforeunload', e => { if (!window.edhQuiet) { e.preventDefault(); e.returnValue = ''; } });
</script>"""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _preset_label(e: sshconfig.Entry) -> str:
    target = e.hostname if e.hostname and e.hostname != e.alias else ""
    return e.alias + (f"  ·  {target}" if target else "")


def _resolved(e: sshconfig.Entry | None) -> str:
    if not e:
        return ""
    where = f"{e.user + '@' if e.user else ''}{e.hostname or e.alias}{':' + str(e.port) if e.port else ''}"
    return f"~/.ssh/config → {where}" + (f" via {e.proxy}" if e.proxy else "")


def build_connect_page():
    apply_theme()
    ui.add_head_html(LEAVE_JS + "<style>body{overflow:hidden}</style>")
    sessions = STATE["sessions"]
    panes: dict[str, ui.element] = {}
    dialogs = ui.element("div")

    @ui.refreshable
    def tabs():
        def tab(key, icon, label, closable=True, tip=""):
            active = STATE["active"] == key
            with ui.element("div").classes("edh-ctab" + (" edh-ctab-active" if active else "")).on(
                    "click", lambda key=key: select(key)) as t:
                ui.icon(icon, size="16px")
                ui.label(label).classes("ellipsis")
                if closable:
                    ui.button(icon="close", on_click=lambda key=key: ask_close(key)).props(
                        "flat round dense size=xs").tooltip("close")
            if tip:
                t.tooltip(tip)

        if STATE["local"]:
            tab("local", "laptop", "This computer", tip="the UI running on this computer")
        for sid, sess in sessions.items():
            tab(sid, "dns", sess.server.name, tip=f"sks-dl v{sess.version} on {sess.server.name}")
        tab("new", "add", "Connect" if not (sessions or STATE["local"]) else "", closable=False,
            tip="connect to a server, or use this computer")

    with ui.element("div").classes("edh-remote-bar"):
        ui.html(logo.img(small=True), sanitize=False)
        with ui.row().classes("edh-ctabs gap-1 no-wrap items-center"):
            tabs()
        ui.space()
        ui.button("Tour", icon="school", on_click=lambda: start_tour()).props(
            "flat dense no-caps size=sm color=grey-5").tooltip("a guided tour of this page")
        ui.button("Quit", icon="power_settings_new", on_click=lambda: ask_quit()).props(
            "flat dense no-caps size=sm color=grey-5").tooltip(
            "closes the app and its connections; download jobs keep running")

    def frame(key, url):  # under ``frames`` whatever the calling context (a button, a dialog …)
        with frames:
            panes[key] = ui.element("iframe").props(
                f'src="{url}" allow="clipboard-write" id="edh-frame-{key}"').classes("edh-remote-frame")

    with ui.element("div").classes("edh-pane") as form_pane:
        panes["new"] = form_pane
        _connect_form(on_connected=lambda sess: add_session(sess), open_local=lambda: open_local())
    frames = ui.element("div")
    if STATE["local"]:
        frame("local", "/local")
    for sid in sessions:
        frame(sid, f"/ui/{sid}")

    def select(key):
        if key not in panes:
            key = "new"
        STATE["active"] = key
        for k, el in panes.items():
            el.set_visibility(k == key)
        tabs.refresh()

    def add_session(sess):
        STATE["seq"] += 1
        sid = f"s{STATE['seq']}"
        sessions[sid] = sess
        frame(sid, f"/ui/{sid}")
        select(sid)

    def open_local():
        if not STATE["local"]:
            STATE["local"] = True
            frame("local", "/local")
        select("local")

    async def close(key):
        if key == "local":
            STATE["local"] = False
        elif key in sessions:
            await sessions.pop(key).close()
        if key in panes:
            panes.pop(key).delete()
        if STATE["active"] == key:
            STATE["active"] = next(reversed(panes), "new") if len(panes) > 1 else "new"
        select(STATE["active"])

    def confirm(title, text, label, fn, color="negative"):
        with dialogs, ui.dialog() as dlg, ui.card().classes("edh-card gap-3").style("width:min(480px,94vw)"):
            ui.label(title).classes("edh-title")
            ui.markdown(text).classes("text-body2")
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat no-caps")

                async def go():
                    dlg.close()
                    await fn()

                ui.button(label, on_click=go).props(f"unelevated no-caps color={color}")
        dlg.on("hide", lambda: dlg.delete())
        dlg.open()

    def ask_close(key):
        if key == "local":
            confirm("Close This computer?", "Download jobs started here keep running in the background; open "
                    "**This computer** again to see them in Jobs.", "Close", lambda: close(key), "primary")
        elif key in sessions:
            name = sessions[key].server.name
            confirm(f"Disconnect from {name}?", "Closes the SSH connection. Download jobs keep running on the "
                    "server; connect again to see them in Jobs.", "Disconnect", lambda: close(key))

    def ask_quit():
        async def quit_():
            ui.run_javascript("window.edhQuiet = true")
            for el in panes.values():
                el.set_visibility(False)
            with form_pane.clear():
                with ui.column().classes("w-full items-center gap-2 py-16"):
                    ui.label("SkySqueezer is closed").classes("edh-title")
                    ui.label("You can close this tab. Download jobs keep running.").classes("edh-muted")
            form_pane.set_visibility(True)
            applog.log.info("quit from the app's Quit button")
            await asyncio.sleep(0.3)
            await _quit()

        n = len(sessions)
        conns = f"its {n} SSH connection{'s' if n != 1 else ''}" if n else "the app"
        confirm("Quit SkySqueezer?", f"Closes {conns}. Download jobs keep running in the background (here and on "
                "the servers) and show up again in Jobs when you open the app.", "Quit", quit_)

    def watch():  # a connection that dropped (network, server reboot): close its tab and say so
        for sid, sess in list(sessions.items()):
            if sess.closed:
                ui.notify(f"connection to {sess.server.name} closed; download jobs keep running there. "
                          "Connect again to see them.", type="warning", timeout=0, close_button=True)
                asyncio.create_task(close(sid))

    async def check_update():
        """Each time the app opens: a newer release is offered (GitHub is asked again, see update.check)."""
        info = await run.io_bound(update.check)
        if info:
            ask_update(info)

    def ask_update(info):
        """A newer release: what is new, and update yes or no. Nothing is downloaded until the user says yes."""
        new = info["version"]
        with dialogs, ui.dialog() as dlg, ui.card().classes("edh-card gap-3").style("width:min(520px,94vw)"):
            ui.label(f"Update to SkySqueezer {new}?").classes("edh-title").props("role=heading aria-level=2")
            ui.label(f"You have {display_version(__version__)}.").classes("text-body2 edh-muted")
            notes, cut = update.notes_excerpt(info.get("notes", ""))
            page = info.get("page", "") if info.get("page", "").startswith("https://") else ""
            if notes and not notes.startswith("#"):  # notes that open with their own heading need no label
                ui.label("What's new").classes("text-body2 text-weight-medium")
            if notes:
                with ui.element("div").classes("edh-update-notes w-full"):
                    ui.markdown(notes).classes("text-body2")
            if page and (cut or not notes):
                ui.link("All release notes" if notes else "What's new", page, new_tab=True).classes("text-body2")
            ui.label("The update comes from the project's GitHub releases and is checked against its checksum "
                     "before it replaces this program. It starts next time you open the app; download jobs, here "
                     "and on servers, keep running.").classes("text-caption edh-muted")
            note = ui.label().classes("text-caption").props("role=status")
            note.set_visibility(False)
            with ui.row().classes("w-full items-center justify-end gap-2"):
                no = ui.button("Not now", on_click=dlg.close).props("flat no-caps")
                yes = ui.button("Update", icon="system_update_alt").props(
                    "unelevated no-caps").classes("edh-primary-btn")

            async def go():
                for b in (no, yes):
                    b.disable()
                yes.props("loading")
                note.classes(replace="text-caption edh-muted")
                note.text = "Downloading and checking …"
                note.set_visibility(True)
                try:
                    await run.io_bound(update.apply, info)
                except Exception as e:  # offline, read-only folder, checksum …: this version keeps working
                    yes.props(remove="loading")
                    yes.text = "Try again"
                    for b in (no, yes):
                        b.enable()
                    note.classes(replace="text-caption text-negative")
                    note.text = f"The update failed: {e}. This version keeps working."
                    return
                dlg.close()
                ui.notify(f"SkySqueezer {new} is installed. It starts next time you open the app.",
                          type="positive", timeout=0, close_button=True)

            yes.on_click(go)
        dlg.on("hide", lambda: dlg.delete())
        dlg.open()

    ui.timer(2.0, watch)
    ui.timer(1.0, check_update, once=True)  # once the page is connected
    select(STATE["active"])

    # ---- guided tour: this page explains connecting; the app tab opened next explains the rest
    def app_tabs():
        return [k for k in panes if k != "new"]

    def start_tour():
        if STATE["active"] != "new":  # on a server's (or This computer's) tab: the tour of that tab
            app_tour(STATE["active"])
            return
        tour.run("connect", tour.connect_steps(apps_open=bool(app_tabs())))

    def app_tour(key):
        select(key)
        ui.run_javascript(f"""(() => {{
            const w = document.getElementById('edh-frame-{key}')?.contentWindow;
            if (w && w.edhRequestTour) w.edhRequestTour();
        }})()""")

    def ended(name, result):
        if name != "connect":
            return
        if result == "done" and app_tabs():
            app_tour(app_tabs()[-1])
        elif result == "done":
            tour.set_stage(tour.APP)  # the next app tab opened carries on
        elif tour.stage() != tour.DONE:
            tour.set_stage(tour.DONE)

    tour.install(ended)
    if tour.stage() == tour.WELCOME:
        tour.welcome(on_start=start_tour, on_skip=lambda: tour.set_stage(tour.DONE), connect=True,
                     replay="Tour in the top bar")


async def _quit():
    for sess in list(STATE["sessions"].values()):
        await sess.close()
    STATE["sessions"].clear()
    app.shutdown()


async def _gone_for(seconds: float) -> bool:
    """Wait until no page has been open for ``seconds`` of time the app could answer in: a stalled event loop
    (busy machine, a long computation) does not count, the browser could not reconnect meanwhile."""
    pages, quiet, step = STATE["pages"], 0.0, 0.25
    while quiet < seconds:
        t = time.monotonic()
        await asyncio.sleep(step)
        if pages:
            return False
        quiet += min(time.monotonic() - t, 2 * step)
    return True


def _track_page(client):
    """Quit when the last app page is gone for QUIT_GRACE seconds (browser tab closed; reloads come back)."""
    pages = STATE["pages"]

    async def gone():
        pages.discard(client.id)
        applog.log.info("app page disconnected (%d open)", len(pages))
        if pages or not await _gone_for(QUIT_GRACE):
            return
        applog.log.info("no app page for %.0f s: quitting (the browser tab was closed or lost its connection)",
                        QUIT_GRACE)
        print("the app page was closed: quitting (download jobs keep running).", flush=True)
        await _quit()

    def back():
        pages.add(client.id)
        applog.log.info("app page connected (%d open)", len(pages))

    pages.add(client.id)
    applog.log.info("app page opened (%d open)", len(pages))
    client.on_connect(back)
    client.on_disconnect(gone)


def _connect_form(on_connected, open_local):
    host_ = ui.element("div")
    servers = remote.saved()
    first = servers[0] if servers else remote.Server(host="")
    presets = {e.alias: e for e in sshconfig.hosts()}
    form = {"host": first.host, "user": first.user, "port": first.port or None, "key_file": first.key_file,
            "cmd": first.cmd, "label": first.label, "auth": "key", "password": "", "passphrase": "",
            "remember": True}

    with ui.column().classes("w-full max-w-[1100px] mx-auto gap-5 px-4 py-8"):
        with ui.row().classes("items-center gap-3 no-wrap"):
            ui.html(logo.img(), sanitize=False)
            with ui.column().classes("gap-0"):
                ui.label("SkySqueezer").classes("edh-brand")
                ui.label(f"v{__version__} · connect to the server that downloads and stores your data").classes(
                    "edh-muted text-caption")
        with ui.row().classes("w-full gap-5 items-start no-wrap max-md:flex-wrap"):
            with ui.card().classes("edh-card grow min-w-0 edh-tour-ssh"):
                ui.label("Connect over SSH").classes("edh-title")
                ui.label("Jobs, downloads, files, API keys and quota all live on the server. This window only "
                         "shows its interface.").classes("edh-muted text-body2")
                if presets:
                    def pick(e):
                        if e.value in presets and e.value != form["host"]:  # asyncssh applies the alias's config
                            form.update(host=e.value, user="", port=None, key_file="", label="")

                    ui.select({a: _preset_label(x) for a, x in presets.items()}, label="From ~/.ssh/config",
                              with_input=True, on_change=pick).props("outlined dense options-dense").classes(
                        "w-full edh-tour-preset").bind_value_from(form, "host", lambda h: h if h in presets else None)
                with ui.row().classes("w-full gap-3 no-wrap max-sm:flex-wrap edh-tour-host"):
                    ui.input("Server", placeholder="hpc.example.org or an ~/.ssh/config alias").bind_value(
                        form, "host").classes("grow")
                    ui.input("User", placeholder="from config").bind_value(form, "user").classes("w-40")
                    ui.number("Port", min=1, max=65535, format="%d", placeholder="22").bind_value(
                        form, "port").classes("w-24")
                ui.label().bind_text_from(form, "host", lambda h: _resolved(presets.get((h or "").strip()))).classes(
                    "edh-muted text-caption edh-mono").bind_visibility_from(
                    form, "host", lambda h: (h or "").strip() in presets)
                ui.toggle({"key": "SSH key / agent", "password": "Password"}).bind_value(form, "auth").props(
                    "no-caps unelevated toggle-color=primary").classes("edh-toggle edh-tour-auth")
                with ui.row().classes("w-full gap-3 no-wrap max-sm:flex-wrap") as key_row:
                    ui.input("Key file", placeholder="default: agent, ~/.ssh/id_ed25519, id_rsa …").bind_value(
                        form, "key_file").classes("grow")
                    ui.input("Key passphrase (if any)", password=True, password_toggle_button=True).bind_value(
                        form, "passphrase").classes("w-64")
                key_row.bind_visibility_from(form, "auth", lambda v: v == "key")
                pw = ui.input("Password", password=True, password_toggle_button=True).bind_value(
                    form, "password").classes("w-full")
                pw.bind_visibility_from(form, "auth", lambda v: v == "password")
                with ui.expansion("Advanced").classes("w-full edh-expansion"):
                    with ui.row().classes("w-full gap-3 no-wrap max-sm:flex-wrap"):
                        pass
                        ui.input("Name for this server").bind_value(form, "label").classes("w-56")
                with ui.row().classes("w-full items-center justify-between edh-tour-connect"):
                    ui.switch("Remember this server (never the password)").bind_value(form, "remember")
                    btn = ui.button("Connect", icon="login").props("unelevated no-caps").classes(
                        "edh-primary-btn px-6")
                status = ui.column().classes("w-full gap-0 edh-mono text-caption")

            with ui.column().classes("w-80 max-md:w-full gap-3 shrink-0"):
                with ui.column().classes("w-full gap-3 edh-tour-servers"):
                    ui.label("Servers").classes("edh-subtitle")
                    if not servers:
                        ui.label("Servers you connect to are listed here.").classes("edh-muted text-caption")
                    for s in servers:
                        with ui.card().classes("edh-card w-full gap-1 py-3") as card:
                            with ui.row().classes("w-full items-center justify-between no-wrap"):
                                with ui.column().classes("gap-0 min-w-0"):
                                    ui.label(s.name).classes("edh-mono text-weight-medium ellipsis")
                                    ui.label(f"{s.user + '@' if s.user else ''}{s.host}"
                                             f"{':' + str(s.port) if s.port else ''}").classes(
                                        "edh-muted text-caption ellipsis")
                                with ui.row().classes("gap-0 no-wrap"):
                                    ui.button(icon="login", on_click=lambda s=s: use(s, go=True)).props(
                                        "flat round color=secondary").tooltip("connect")
                                    ui.button(icon="edit", on_click=lambda s=s: use(s)).props("flat round").tooltip(
                                        "fill the form")
                                    ui.button(icon="delete_outline", on_click=lambda s=s, c=card: (
                                        remote.forget(s), c.delete())).props("flat round color=grey-6").tooltip("forget")
                ui.label("Or").classes("edh-subtitle q-mt-sm")
                with ui.card().classes("edh-card w-full gap-2 py-3 edh-tour-local"):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        with ui.column().classes("gap-0 min-w-0"):
                            ui.label("This computer").classes("text-weight-medium")
                            ui.label("download here, no server: jobs, files and keys stay on this computer").classes(
                                "edh-muted text-caption")
                        ui.button(icon="laptop", on_click=lambda: open_local()).props(
                            "flat round color=secondary").tooltip("use on this computer")

    def log(msg, cls="edh-muted"):
        with status:
            ui.label(msg).classes(cls)

    def later(fn):  # under host_, not the dialog or card that asked (deleted when it closes)
        with host_:
            ui.timer(0.01, fn, once=True)

    def use(s, go=False):
        form.update(host=s.host, user=s.user, port=s.port or None, key_file=s.key_file, cmd=s.cmd, label=s.label)
        if go:
            later(connect)

    def server() -> remote.Server:
        return remote.Server(host=(form["host"] or "").strip(), user=(form["user"] or "").strip(),
                             port=int(form["port"] or 0), key_file=(form["key_file"] or "").strip(),
                             cmd=(form["cmd"] or "").strip(), label=(form["label"] or "").strip())

    def dialog(title, text, actions, extra=None):
        with host_, ui.dialog() as dlg, ui.card().classes("edh-card gap-3").style("width:min(560px,94vw)"):
            ui.label(title).classes("edh-title")
            ui.markdown(text).classes("text-body2")
            if extra:
                extra()
            with ui.row().classes("w-full justify-end gap-2"):
                ui.button("Cancel", on_click=dlg.close).props("flat no-caps")
                for label, fn in actions:
                    ui.button(label, on_click=lambda fn=fn: (dlg.close(), fn())).props(
                        "unelevated no-caps").classes("edh-primary-btn")
        dlg.on("hide", lambda: dlg.delete())
        dlg.open()

    async def connect(install_ok=False):
        s = server()
        if not s.host:
            ui.notify("enter a server", type="warning")
            return
        status.clear()
        btn.props("loading")
        try:
            sess = await remote.open_session(
                s, password=form["password"] if form["auth"] == "password" else None,
                passphrase=form["passphrase"] if form["auth"] == "key" else None, log=log, install_ok=install_ok)
        except remote.UnknownHost as e:
            def ok(e=e):  # bind: Python unbinds ``e`` when the except block ends
                remote.trust(e.host, e.port, e.key, e.path)
                later(lambda: connect(install_ok))

            dialog("Unknown server", f"First connection to **{e.host}**. Check that its key fingerprint is the "
                   f"expected one:\n\n`{e.algorithm}  {e.fingerprint}`\n\nTrusting it adds it to "
                   f"`{e.path or '~/.ssh/known_hosts'}`, like answering *yes* in ssh.", [("Trust and connect", ok)])
            return
        except remote.SetupNeeded:
            dialog("Set up the server",
                   "The server needs a Python environment for the downloads (numpy, zarr, icechunk …, about "
                   "300 MB from PyPI, once). Only the app's code is sent afterwards (a few hundred KB, when it "
                   "changes). It is created in `~/.local/share/sks-dl` with `uv` (fetched there if the server has none): no admin rights needed.",
                   [("Set up and connect", lambda: later(lambda: connect(True)))])
            return
        except remote.SetupFailed as e:
            log(str(e), "text-negative")
            return
        except asyncssh.PermissionDenied:
            log("authentication failed: check the user, the key (or its passphrase), or use Password.",
                "text-negative")
            return
        except asyncssh.KeyImportError as e:
            log(f"cannot read the key: {e} (a passphrase-protected key needs its passphrase)", "text-negative")
            return
        except (OSError, asyncssh.Error, RuntimeError, TimeoutError) as e:
            log(f"{type(e).__name__}: {e}", "text-negative")
            return
        finally:
            btn.props(remove="loading")
        if form["remember"]:
            remote.remember(s)
        form["password"] = form["passphrase"] = ""
        status.clear()
        on_connected(sess)

    btn.on_click(lambda: connect())


def _warm_up(delay: float = 1.5):
    """While the connect page is on screen: import the app's interface and the download machinery (pandas, zarr,
    icechunk …, ~1 s), so the first server tab or This computer opens without that wait."""
    time.sleep(delay)  # the connect page first
    for name in ("skysqueezer.gui.app", "skysqueezer.service"):
        try:
            importlib.import_module(name)
        except Exception:  # the page that needs it imports it again and reports the problem
            applog.log.warning("warm-up import of %s failed", name, exc_info=True)


def serve_local(port: int = 0, open_browser: bool = True):
    from .auth import TokenMiddleware

    port = port or _free_port()
    tok = secrets.token_urlsafe(18)
    app.add_middleware(TokenMiddleware, token=tok)

    @ui.page("/")
    def index(client: Client):
        _track_page(client)
        build_connect_page()

    @ui.page("/ui/{sid}")
    def server_ui(sid: str):
        from .app import build_page

        sess = STATE["sessions"].get(sid)
        if not sess or sess.closed:
            ui.label("this connection is closed")
            return
        build_page(sess.backend, embedded=True)

    @ui.page("/local")
    def local():
        from .app import build_page

        build_page(backend.Local(), local=True, embedded=True)

    async def close():
        for sess in list(STATE["sessions"].values()):
            await sess.close()

    app.on_shutdown(close)
    app.on_shutdown(lambda: applog.log.info("app stopped"))
    app.on_startup(lambda: threading.Thread(target=_warm_up, name="sks-dl-warm-up", daemon=True).start())
    app.on_startup(lambda: asyncio.create_task(applog.watch_loop()))
    app.on_exception(lambda e: applog.log.error("interface error", exc_info=e))
    path = f"/?token={tok}"
    print("SkySqueezer (connects to a server over SSH)")
    print(f"  http://localhost:{port}{path}")
    print("  Closing the browser tab (or Ctrl+C) quits; download jobs keep running.")
    if applog.path("app").exists():
        print(f"  Log: {applog.path('app')}")
    sys.stdout.flush()
    ui.run(host="127.0.0.1", port=port, title="SkySqueezer", show=path if open_browser else False, reload=False,
           favicon=logo.PNG_DATA_URL, dark=True, show_welcome_message=False, reconnect_timeout=RECONNECT_S, storage_secret=secrets.token_hex(16),
           uvicorn_logging_level="warning")
