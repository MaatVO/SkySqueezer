"""Output on network storage: an SFTP login (e.g. of a NAS) mounted as a folder with ``sshfs``, without root, and the
check that keeps a job from writing to the local disk when its storage is not mounted.

* ``connect`` mounts ``user@host:/folder`` for this account. The password goes to sshfs on its stdin: never on a
  command line, never on disk. sshfs keeps it in memory, to reconnect by itself after the network was down.
* The folder under a mount is made read-only once mounted over. If the mount goes away, writing there fails instead
  of filling the local disk.
* A job records the network mounts its folders are on (``needed``). Without them it waits (``runner``), and it
  continues when they are back.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .paths import config_dir, data_dir
from .util import read_json, write_json_atomic

NETWORK_FS = {"cifs", "smb3", "smbfs", "nfs", "nfs4", "fuse.sshfs", "fuse.rclone", "9p", "afpfs", "davfs",
              "fuse.gvfsd-fuse"}
LOCAL_FS = {"ext4", "ext3", "xfs", "btrfs", "zfs", "f2fs"}
SSH = "ssh"  # replaced in tests
MOUNTS = Path("/proc/mounts")
MOUNT_TIMEOUT = 45
RETRY = 10  # seconds between two looks at a lost storage
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_USER = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")
_LOCK = threading.Lock()
# what a lost connection looks like in an error: EIO, ENOTCONN, EHOSTDOWN, ESTALE, ENODEV
_IO_ERROR = re.compile(r"input/output error|transport endpoint is not connected|socket not connected|stale file handle"
                       r"|host is down|\b(?:os error|errno) (?:5|19|107|112|116)\b", re.I)


class StorageError(ValueError):
    """Cannot connect the storage (the message is for the user)."""


# ------------------------------------------------------------------ what is mounted

def is_network(fs: str) -> bool:
    return fs in NETWORK_FS or fs.startswith("fuse.sshfs")


def mounts() -> list[dict]:
    """[{point, fs, source}] in mount order; a later mount on the same point hides the earlier one."""
    def text(s):  # the kernel writes spaces and such as octal
        return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), s)

    try:
        rows = [line.split() for line in MOUNTS.read_text().splitlines()]
    except OSError:
        return []
    return [{"point": text(r[1]), "fs": r[2], "source": text(r[0])} for r in rows if len(r) > 2]


def mount_of(path: str | Path) -> dict:
    """The mount holding ``path``: the longest mount point that contains it."""
    best = {"point": "/", "fs": "", "source": ""}
    rp = os.path.realpath(path)
    for m in mounts():
        if (rp == m["point"] or rp.startswith(m["point"].rstrip("/") + "/")) and len(m["point"]) >= len(best["point"]):
            best = m
    return best


def needed(paths) -> list[dict]:
    """The network mounts that ``paths`` are on, to record in a job."""
    out = {}
    for p in paths:
        m = mount_of(p)
        if is_network(m["fs"]):
            out[m["point"]] = m
    return list(out.values())


def recorded(meta: dict) -> list[dict]:
    """The mounts ``needed`` recorded in a job.json (none for older jobs)."""
    st = meta.get("storage")
    return [m for m in st if isinstance(m, dict) and isinstance(m.get("point"), str)] if isinstance(st, list) else []


def missing(need: list[dict]) -> list[dict]:
    """The recorded mounts that are not mounted now. Reads only the mount table, so it never hangs on a dead server.
    An automount point counts as mounted: using it mounts it."""
    now = {m["point"]: m["fs"] for m in mounts()}
    return [m for m in need if not (is_network(now.get(m.get("point"), "")) or now.get(m.get("point")) == "autofs")]


def reachable(point: str, timeout: float = 20) -> bool:
    """Whether the folder answers. Asked in a thread: a dead network mount can block for minutes."""
    ok = []

    def look():
        try:
            os.listdir(point)
            ok.append(True)
        except OSError:
            pass

    t = threading.Thread(target=look, daemon=True)
    t.start()
    t.join(timeout)
    return bool(ok)


def lost(need: list[dict]) -> list[dict]:
    """The recorded mounts that are gone or do not answer."""
    gone = missing(need)
    return gone + [m for m in need if m not in gone and not reachable(m["point"])]


def require(need: list[dict]) -> None:
    gone = lost(need)
    if gone:
        raise StorageError("storage not connected: " + ", ".join(f"{m.get('source')} at {m['point']}" for m in gone))


def is_io_error(e: BaseException | str) -> bool:
    return bool(_IO_ERROR.search(str(e)))


# ------------------------------------------------------------------ storages this account connected

def _book() -> Path:
    return config_dir() / "storages.json"


def remembered() -> list[dict]:
    """[{host, user, port, folder, point}] (no passwords)."""
    return [r for r in read_json(_book(), [], list) if isinstance(r, dict) and r.get("host") and r.get("point")]


def _remember(entry: dict) -> None:
    write_json_atomic(_book(), [entry] + [r for r in remembered() if r["point"] != entry["point"]])


def listing() -> list[dict]:
    """The remembered storages, with whether each one is mounted."""
    now = {m["point"]: m["fs"] for m in mounts()}
    return [{**r, "mounted": is_network(now.get(r["point"], ""))} for r in remembered()]


def not_connected(path: str | Path) -> dict | None:
    """The remembered storage ``path`` belongs to, when it is not mounted: writing there would miss the storage."""
    rp = os.path.abspath(os.path.expanduser(path))
    return next((r for r in listing() if not r["mounted"]
                 and (rp == r["point"] or rp.startswith(r["point"] + "/"))), None)


def target_of(mount: dict) -> dict:
    """The login to connect a lost mount again: the remembered one, else what it was mounted from
    (``user@host:/folder``, as sshfs shows it in the mount table)."""
    for r in remembered():
        if r["point"] == mount["point"]:
            return r
    m = re.fullmatch(r"(?:([^@:]+)@)?([^@:]+):(.*)", mount.get("source") or "")
    return {"host": m[2] if m else "", "user": (m[1] or "") if m else "", "port": 0,
            "folder": (m[3] if m else "") or "/", "point": mount["point"]}


# ------------------------------------------------------------------ sshfs

def _env() -> dict:
    """The environment for the system's own programs: English messages, and without the library path the packaged
    executable sets for itself."""
    env = {**os.environ, "LC_ALL": "C"}
    if getattr(sys, "frozen", False):
        orig = env.pop("LD_LIBRARY_PATH_ORIG", None)
        env.pop("LD_LIBRARY_PATH", None)
        if orig:
            env["LD_LIBRARY_PATH"] = orig
    return env


def _run(cmd: list[str], timeout: float = 60, stdin: str | None = None, **kw) -> tuple[int, str]:
    """(exit code, output). The output goes to a file: sshfs leaves ssh running, which would keep a pipe open."""
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL, stdout=out,
                             stderr=subprocess.STDOUT, env=_env(), start_new_session=True, **kw)
        try:
            p.communicate(stdin.encode() if stdin is not None else None, timeout=timeout)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            rc = -1
        out.seek(0)
        return rc, out.read().decode(errors="replace").strip()


def unsupported() -> str | None:
    """Why this machine cannot mount an SFTP storage, or None."""
    if not sys.platform.startswith("linux"):
        return "connecting an SFTP storage needs Linux: connect to a Linux server, or mount the storage yourself"
    if not os.path.exists("/dev/fuse") or not _fusermount():
        return "this machine has no FUSE (the fuse3 package): its admin must install it first"
    if not shutil.which("ssh"):
        return "this machine has no ssh client"
    return None


def _fusermount() -> str | None:
    return shutil.which("fusermount3") or shutil.which("fusermount")


def find_sshfs() -> str | None:
    own = [data_dir() / "bin" / "sshfs", Path.home() / ".local/bin/sshfs"]
    return shutil.which("sshfs") or next((str(p) for p in own if os.access(p, os.X_OK)), None)


def install_sshfs() -> str:
    """sshfs from the distribution's own package, unpacked into this account's app folder (no root)."""
    if not (shutil.which("apt-get") and shutil.which("dpkg-deb")):
        raise StorageError("sshfs is not installed on this machine: ask its admin to install the sshfs package")
    with tempfile.TemporaryDirectory(prefix="sks-sshfs-") as tmp:
        rc, out = _run(["apt-get", "download", "sshfs"], 120, cwd=tmp)
        deb = next(Path(tmp).glob("sshfs_*.deb"), None)
        if rc or deb is None:
            raise StorageError(f"could not download the sshfs package: {_last(out)}")
        rc, out = _run(["dpkg-deb", "-x", str(deb), f"{tmp}/x"])
        exe = Path(tmp) / "x/usr/bin/sshfs"
        if rc or not exe.is_file():
            raise StorageError(f"could not unpack the sshfs package: {_last(out)}")
        rc, out = _run([str(exe), "--version"])
        if rc:
            raise StorageError(f"sshfs does not run on this machine: {_last(out)}")
        dest = data_dir() / "bin" / "sshfs"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exe, dest.with_suffix(".new"))
        os.replace(dest.with_suffix(".new"), dest)
    return str(dest)


def _last(out: str) -> str:
    lines = [x.strip() for x in out.splitlines() if x.strip()]
    return lines[-1] if lines else "no answer"


# ------------------------------------------------------------------ the server's identity

def check_login(host: str, user: str, port: int, folder: str) -> None:
    if not _HOST.fullmatch(host or ""):
        raise StorageError("enter the storage's host name, or its name in the SSH configuration")
    if user and not _USER.fullmatch(user):
        raise StorageError("the user name has characters that are not allowed")
    if not 0 <= int(port or 0) <= 65535:
        raise StorageError("the port must be between 1 and 65535")
    if any(ord(c) < 32 for c in folder):
        raise StorageError("the folder has characters that are not allowed")


def _dest(host: str, user: str) -> str:
    return f"{user}@{host}" if user else host


def _knock(host: str, user: str, port: int, *opts: str) -> str:
    """ssh's answer to a login without credentials: shows whether the server answers and its key is known."""
    cmd = [SSH, "-T", "-o", "BatchMode=yes", "-o", "PreferredAuthentications=none", "-o", "ConnectTimeout=15",
           "-o", "ControlPath=none", *opts, *(["-p", str(port)] if port else []), _dest(host, user), "true"]
    return _run(cmd, 40)[1]


def _new_host_key(host: str, user: str, port: int) -> tuple[str, str]:
    """(known_hosts lines, fingerprint) of a server whose key is not known yet."""
    with tempfile.TemporaryDirectory(prefix="sks-key-") as tmp:
        kh = Path(tmp) / "known_hosts"
        _knock(host, user, port, "-o", f"UserKnownHostsFile={kh}", "-o", "GlobalKnownHostsFile=/dev/null",
               "-o", "StrictHostKeyChecking=accept-new")
        lines = kh.read_text() if kh.exists() else ""
        if not lines.strip():
            raise StorageError(f"could not read the host key of {host}")
        return lines, _run(["ssh-keygen", "-lf", str(kh)])[1]


def check_host(host: str, user: str, port: int, accept: str | None = None) -> str | None:
    """None when the server's key is known. Otherwise its fingerprint, for the user to accept: called again with
    ``accept`` (that fingerprint), the key is added to known_hosts, provided it is still the same."""
    out = _knock(host, user, port, "-o", "StrictHostKeyChecking=yes")
    if "IDENTIFICATION HAS CHANGED" in out:
        raise StorageError(f"the host key of {host} is not the one in known_hosts: someone may be impersonating it. "
                           "If the storage was reinstalled, remove its old line from ~/.ssh/known_hosts")
    if "Host key verification failed" not in out:
        if "Permission denied" in out or not out:
            return None  # it answered and asks for a login
        raise StorageError(f"cannot reach {host}: {_last(out)}")
    lines, fingerprint = _new_host_key(host, user, port)
    if accept != fingerprint:
        return fingerprint
    kh = Path.home() / ".ssh/known_hosts"
    kh.parent.mkdir(mode=0o700, exist_ok=True)
    old = kh.read_text() if kh.exists() else ""
    with open(kh, "a") as f:
        f.write(("\n" if old and not old.endswith("\n") else "") + lines)
    return None


# ------------------------------------------------------------------ connect and disconnect

def _point_for(host: str, folder: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{host}-{folder.strip('/')}").strip("-.")
    return str(data_dir() / "storage" / name)


def connect(host: str, user: str = "", port: int = 0, folder: str = "/", password: str = "",
            point: str | None = None) -> dict:
    """Mount the storage's ``folder`` and return {point, already}. Without ``password`` this account's SSH keys are
    used. ``point``: mount at this folder again (a job's output path must not change)."""
    host, user, folder = host.strip(), user.strip(), folder.strip() or "/"
    port = int(port or 0)
    check_login(host, user, port, folder)
    if "\n" in password or "\r" in password:
        raise StorageError("the password has characters that are not allowed")
    why = unsupported()
    if why:
        raise StorageError(why)
    source = f"{_dest(host, user)}:{folder}"
    with _LOCK:  # a double click mounts once
        for m in mounts():
            if m["fs"].startswith("fuse.sshfs") and m["source"] == source and point in (None, m["point"]):
                if reachable(m["point"]):
                    _remember({"host": host, "user": user, "port": port, "folder": folder, "point": m["point"]})
                    return {"point": m["point"], "already": True}
        point = os.path.abspath(os.path.expanduser(point or _point_for(host, folder)))
        there = [m for m in mounts() if m["point"] == point]
        if there:  # only an sshfs mount that stopped answering is replaced
            if not there[-1]["fs"].startswith("fuse.sshfs") or reachable(point):
                raise StorageError(f"{point} already has something else mounted")
            _run([_fusermount(), "-uz", point])
        exe = find_sshfs() or install_sshfs()
        _mount(exe, source, port, password, point, host)
        _remember({"host": host, "user": user, "port": port, "folder": folder, "point": point})
    return {"point": point, "already": False}


def _mount(exe: str, source: str, port: int, password: str, point: str, host: str) -> None:
    p = Path(point)
    p.mkdir(parents=True, exist_ok=True)
    under = os.open(p, os.O_RDONLY | os.O_DIRECTORY)  # still the folder itself once the storage is mounted over it
    mode = os.fstat(under).st_mode & 0o777
    ok = False
    try:
        os.fchmod(under, 0o700)  # mounting needs write permission
        if os.listdir(under):
            raise StorageError(f"{point} is not empty: files were written there while the storage was not connected. "
                               "Move them away first")
        opts = ["reconnect", "idmap=user", "ServerAliveInterval=15", "ServerAliveCountMax=3", "ConnectTimeout=15",
                "StrictHostKeyChecking=yes", "ControlPath=none"]
        if password:
            opts += ["password_stdin", "PubkeyAuthentication=no", "NumberOfPasswordPrompts=1"]
        else:
            opts += ["BatchMode=yes"]
        if SSH != "ssh":
            opts.append(f"ssh_command={SSH}")
        cmd = [exe, source, point, *(x for o in opts for x in ("-o", o)), *(["-p", str(port)] if port else [])]
        rc, out = _run(cmd, MOUNT_TIMEOUT, stdin=password + "\n" if password else None)
        if rc or not any(m["point"] == point for m in mounts()):
            raise StorageError(_why(out, host, bool(password)))
        ok = True
        if not reachable(point):
            ok = False
            _run([_fusermount(), "-uz", point])
            raise StorageError(f"connected to {host}, but the folder cannot be read")
    finally:
        os.fchmod(under, 0o500 if ok else mode)
        os.close(under)


def _why(out: str, host: str, password: bool) -> str:
    low = out.lower()
    if "no such file" in low:
        return "the storage has no such folder (over SFTP, a NAS lists its shared folders under /)"
    if "permission denied" in low or "connection reset by peer" in low or "authentication" in low:
        return (f"{host} refused the login: check the user and the password" if password else
                f"{host} refused this account's SSH keys: enter the password")
    return f"could not connect {host}: {_last(out)}"


def disconnect(point: str) -> None:
    if not any(m["point"] == point and m["fs"].startswith("fuse.sshfs") for m in mounts()):
        return
    rc, out = _run([_fusermount(), "-u", point])
    if rc:
        raise StorageError("the storage is in use: " + _last(out))


# ------------------------------------------------------------------ a local place for temporary chunks

def local_tmp() -> dict | None:
    """The local folder with the most free space that this account can write to, for a job's temporary chunks:
    {path, free_gb}."""
    user = Path.home().name
    best = None
    places = [(data_dir(), data_dir() / "tmp")]
    for m in mounts():
        if m["fs"] in LOCAL_FS and m["point"] != "/" and not m["point"].startswith(("/boot", "/snap", "/var")):
            root = Path(m["point"])
            own = root / user
            base = own if os.path.isdir(own) else root
            places.append((base, own / "sks-tmp"))
    for base, path in places:
        try:
            if os.access(base, os.W_OK | os.X_OK):
                free = shutil.disk_usage(base).free
                if best is None or free > best[0]:
                    best = (free, path)
        except OSError:
            continue
    return {"path": str(best[1]), "free_gb": best[0] / 1e9} if best else None


# ------------------------------------------------------------------ waiting for a lost storage

def wait_back(need: list[dict], stopped) -> bool:
    """Wait until every mount in ``need`` answers (True) or ``stopped()`` (False); at least ``RETRY`` seconds."""
    while True:
        t = time.time()
        while time.time() - t < RETRY:
            if stopped():
                return False
            time.sleep(min(1.0, RETRY))
        if not lost(need):
            return True
