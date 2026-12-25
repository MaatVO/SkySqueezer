"""The laptop side: remembered servers (no secrets), and the connect page renders without a session."""

import json


def test_remembered_servers(home):
    from skysqueezer import remote

    a = remote.Server(host="hpc.example.org", user="me", key_file="~/.ssh/id_ed25519")
    remote.remember(a)
    remote.remember(remote.Server(host="other", label="lab"))
    remote.remember(a)  # moves to the top, no duplicate
    names = [s.name for s in remote.saved()]
    assert names == ["me@hpc.example.org", "lab"]
    raw = (home / "cfg" / "servers.json").read_text()
    assert "password" not in raw and "passphrase" not in raw and json.loads(raw)[0]["port"] == 0  # 0: ~/.ssh/config, else 22
    remote.forget(a)
    assert [s.name for s in remote.saved()] == ["lab"]


class _FakeConn:
    """Records the shell commands; ``ok`` holds the python paths whose probe import succeeds, ``dirs`` the folders
    that exist (for ``test -d``/``test -e``)."""

    def __init__(self, ok, dirs=()):
        self.ok, self.cmds, self.dirs = set(ok), [], set(dirs)

    async def run(self, cmd, check=False):
        import shlex
        from types import SimpleNamespace

        inner = shlex.split(cmd)[2]
        self.cmds.append(inner)
        if inner.startswith('printf %s "$HOME"'):
            return SimpleNamespace(exit_status=0, stdout="/home/u")
        if " -c " in inner and "import aiohttp" in inner:
            return SimpleNamespace(exit_status=0 if shlex.split(inner)[0] in self.ok else 1, stdout="")
        if inner.startswith("command -v uv"):
            return SimpleNamespace(exit_status=0, stdout="")
        if inner.startswith("test -d ") and " && ! test -e " in inner:  # _state_dir: only the old folder?
            old, new = (shlex.split(x)[2] for x in inner.split(" && ! "))
            return SimpleNamespace(exit_status=0 if old in self.dirs and new not in self.dirs else 1, stdout="")
        return SimpleNamespace(exit_status=0, stdout="")

    async def create_process(self, cmd, term_type=None):
        self.cmds.append(cmd)

        class P:
            stdout = self._lines()
            returncode = 0

            async def wait(self):
                pass
        self.ok.add(f"/home/u/.local/share/sks-dl/venv-{__import__('skysqueezer.remote').remote.DEPS_ID}/bin/python")
        return P()

    async def _lines(self):
        if False:
            yield ""


def test_existing_server_keeps_its_environment(monkeypatch):
    import asyncio

    from skysqueezer import remote

    legacy = "/home/u/.local/share/sks-dl/venv/bin/python"
    monkeypatch.setattr(remote, "OPTIONAL_DEPS", [])  # the same packages as before: nothing to install
    assert asyncio.run(remote._python(_FakeConn({legacy}), "/home/u/.local/share/sks-dl")) == legacy


def test_grib_support_gets_a_new_environment_and_may_fail(monkeypatch):
    """Adding the optional GRIB packages builds a new environment once; their failure does not stop the setup."""
    import asyncio

    from skysqueezer import remote

    legacy = "/home/u/.local/share/sks-dl/venv/bin/python"
    conn = _FakeConn({legacy})
    assert asyncio.run(remote._python(conn, "/home/u/.local/share/sks-dl")) is None
    orig = conn.create_process

    async def optional_fails(cmd, term_type=None):
        p = await orig(cmd, term_type)
        if "eccodes" in cmd:
            p.returncode = 1
        return p

    conn.create_process = optional_fails
    said = []
    asyncio.run(remote.setup(conn, log=said.append))
    assert any("eccodes" in c for c in conn.cmds)
    assert any("GRIB support could not be installed" in m for m in said)


def test_new_dependencies_install_beside_the_running_environment(monkeypatch):
    """A newer app needing other packages must not rebuild the environment a running job uses."""
    import asyncio

    from skysqueezer import remote

    monkeypatch.setattr(remote, "DEPS", remote.DEPS + ["somethingnew>=1"])
    monkeypatch.setattr(remote, "DEPS_ID", "newdeps123")
    legacy = "/home/u/.local/share/sks-dl/venv/bin/python"
    conn = _FakeConn({legacy})
    assert asyncio.run(remote._python(conn, "/home/u/.local/share/sks-dl")) is None  # needs setup
    asyncio.run(remote.setup(conn))
    touched = " ".join(conn.cmds)
    assert "venv-newdeps123" in touched
    assert "/sks-dl/venv " not in touched + " " and "--clear /home/u/.local/share/sks-dl/venv'" not in touched
    for c in conn.cmds:
        if "--clear" in c:
            assert "venv-newdeps123" in c, f"rebuilds an environment in use: {c}"


def test_a_server_from_before_the_rename_keeps_its_folder():
    import asyncio

    from skysqueezer import remote

    old, new = "/home/u/.local/share/edh-dl", "/home/u/.local/share/sks-dl"
    assert asyncio.run(remote._state_dir(_FakeConn(set()))) == new
    assert asyncio.run(remote._state_dir(_FakeConn(set(), dirs={old}))) == old  # its jobs and keys stay found
    assert asyncio.run(remote._state_dir(_FakeConn(set(), dirs={old, new}))) == new


def test_uv_build_for_the_server():
    from skysqueezer import remote

    assert remote._uv_target("Linux x86_64") == "x86_64-unknown-linux-musl"  # static: any glibc
    assert remote._uv_target("Linux aarch64") == "aarch64-unknown-linux-musl"
    assert remote._uv_target("Darwin arm64") == "aarch64-apple-darwin"
    assert remote._uv_target("Linux mips") is None and remote._uv_target("") is None


class _NoUvConn(_FakeConn):
    """A server without uv anywhere and whose python3 has no ensurepip (Debian without python3-venv, no sudo)."""

    def __init__(self, fetch_ok=True):
        super().__init__(set())
        self.fetch_ok, self.unpacked = fetch_ok, False

    async def run(self, cmd, check=False):
        import shlex
        from types import SimpleNamespace

        inner = shlex.split(cmd)[2]
        if inner.startswith("command -v uv"):
            self.cmds.append(inner)
            return SimpleNamespace(exit_status=1, stdout="")
        if inner.startswith("test -x ") and "/uv" in inner:
            self.cmds.append(inner)
            return SimpleNamespace(exit_status=1, stdout="")
        if inner.startswith("test -x ") and inner.endswith("/bin/python"):  # no environment yet
            self.cmds.append(inner)
            return SimpleNamespace(exit_status=1, stdout="")
        if inner == "uname -sm":
            self.cmds.append(inner)
            return SimpleNamespace(exit_status=0, stdout="Linux x86_64")
        if "sys.version_info" in inner:  # python3 is 3.12
            self.cmds.append(inner)
            return SimpleNamespace(exit_status=0, stdout="1")
        if "import ensurepip" in inner:
            self.cmds.append(inner)
            return SimpleNamespace(exit_status=1, stdout="")
        if inner.startswith("if command -v curl"):
            self.cmds.append(inner)
            return SimpleNamespace(exit_status=0 if self.fetch_ok else 1, stdout="")
        if "tar -xzf" in inner:
            self.cmds.append(inner)
            self.unpacked = True
            return SimpleNamespace(exit_status=0, stdout="uv 0.9.0")
        return await super().run(cmd, check)


def test_a_server_without_uv_or_venv_gets_its_own_uv():
    """No sudo, no python3-venv: the app puts uv in its own folder and builds the environment with it."""
    import asyncio

    from skysqueezer import remote

    conn = _NoUvConn()
    asyncio.run(remote.setup(conn))
    uv = "/home/u/.local/share/sks-dl/bin/uv"
    assert conn.unpacked and any("uv-x86_64-unknown-linux-musl.tar.gz" in c for c in conn.cmds)
    assert any(f"{uv} venv --python 3.12 --clear" in c for c in conn.cmds)
    assert not any("python3 -m venv" in c for c in conn.cmds)


def test_uv_is_sent_from_this_computer_when_the_server_cannot_download(monkeypatch):
    import asyncio

    from skysqueezer import remote

    sent = {}

    class _Sftp:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            pass

        def open(self, path, mode):
            sent["path"] = path

            class F:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *a):
                    pass

                async def write(self, data):
                    sent["data"] = data
            return F()

    conn = _NoUvConn(fetch_ok=False)
    conn.start_sftp_client = lambda: _Sftp()
    monkeypatch.setattr(remote, "_download", lambda url: b"tgz")
    asyncio.run(remote.setup(conn))
    assert sent == {"path": "/home/u/.local/share/sks-dl/bin/uv.tar.gz", "data": b"tgz"} and conn.unpacked


def test_no_uv_and_no_ensurepip_says_what_to_do(monkeypatch):
    import asyncio

    import pytest

    from skysqueezer import remote

    conn = _NoUvConn(fetch_ok=False)
    monkeypatch.setattr(remote, "_download", lambda url: (_ for _ in ()).throw(OSError("offline")))
    conn.start_sftp_client = lambda: None
    with pytest.raises(remote.SetupFailed, match="ensurepip"):
        asyncio.run(remote.setup(conn))
