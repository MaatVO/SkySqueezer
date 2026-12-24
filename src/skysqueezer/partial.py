"""Read a part of a Blosc-compressed Zarr chunk without downloading or decoding the rest.

An ARCO-ERA5 chunk holds the whole globe on every level for one hour: about 85 MB for 37 pressure levels, of which a
job often wants one level or a few rows. A Blosc frame is a 16-byte header, a table of block offsets, and blocks of
(here) 512 kB that are compressed independently. So the header and table are read first, with an HTTP range request,
then only the blocks that hold the wanted values.

The blocks fetched are kept as one file: ``MAGIC``, a short JSON header saying which blocks of the original chunk they
are, and a valid Blosc frame made of just them. A whole chunk is kept as it was downloaded; ``take`` reads both.
"""

import io
import json
import struct
from dataclasses import dataclass

import numcodecs

HEAD = 4096  # bytes of the first request: the header and the offsets of up to 1,000 blocks
JOIN = 1 << 20  # wanted blocks with less than this many bytes between them are fetched in one request
MAGIC = b"SKSPART1"
MEMCPYED = 0x2  # header flag: the values are stored as they are, without a table
MAX_FRACTION = 0.85  # when the wanted blocks are more than this share of the chunk, the whole chunk is fetched
TRIES = 4  # how often a chunk replaced on the server while its parts were read is started over


class Changed(Exception):
    """The object was replaced on the server between two range requests."""


class NotBlosc(ValueError):
    """The bytes are not a Blosc frame this module can take apart."""


@dataclass
class Frame:
    flags: int
    head: bytes  # version, versionlz, flags, typesize
    nbytes: int
    blocksize: int
    cbytes: int
    starts: tuple[int, ...]  # where each block begins in the frame

    @property
    def n(self) -> int:
        return -(-self.nbytes // self.blocksize)

    def block_size(self, i: int) -> int:
        return min(self.blocksize, self.nbytes - i * self.blocksize)

    def extents(self, blocks) -> dict[int, tuple[int, int]]:
        """Where each of ``blocks`` lies in the frame. Several threads may have written them out of order."""
        if self.flags & MEMCPYED:
            return {i: (16 + i * self.blocksize, 16 + i * self.blocksize + self.block_size(i)) for i in blocks}
        order = sorted(self.starts)
        after = dict(zip(order, [*order[1:], self.cbytes]))
        return {i: (self.starts[i], after[self.starts[i]]) for i in blocks}

    def blocks(self, ranges) -> list[int]:
        """The blocks that hold these byte ranges of the uncompressed chunk."""
        out = set()
        for a, b in ranges:
            if b > a:
                out.update(range(a // self.blocksize, (b - 1) // self.blocksize + 1))
        if out and max(out) >= self.n:
            raise NotBlosc("the chunk is smaller than its metadata says")
        if self.n > 1 and out == {self.n - 1}:  # a frame cannot consist of only the last, shorter block
            out.add(self.n - 2)
        return sorted(out)


def table_end(head: bytes) -> int:
    """How many bytes the header and the block table take."""
    if len(head) < 16 or head[0] != 2:
        raise NotBlosc("not a Blosc frame")
    nbytes, blocksize, _ = struct.unpack("<iii", head[4:16])
    if nbytes <= 0 or blocksize <= 0:
        raise NotBlosc("an empty or damaged Blosc frame")
    return 16 if head[2] & MEMCPYED else 16 + 4 * -(-nbytes // blocksize)


def parse(head: bytes) -> Frame:
    end = table_end(head)
    if len(head) < end:
        raise NotBlosc("truncated Blosc frame")
    nbytes, blocksize, cbytes = struct.unpack("<iii", head[4:16])
    starts = struct.unpack(f"<{(end - 16) // 4}i", head[16:end])
    if starts and (min(starts) < end or max(starts) >= cbytes):
        raise NotBlosc("damaged Blosc block table")
    return Frame(head[2], head[:4], nbytes, blocksize, cbytes, starts)


def build(fr: Frame, blocks: list[int], data: list[bytes]) -> bytes:
    """A Blosc frame of only ``blocks`` (ascending), whose compressed bytes are ``data``."""
    table = 0 if fr.flags & MEMCPYED else 4 * len(blocks)
    starts, pos = [], 16 + table
    for d in data:
        starts.append(pos)
        pos += len(d)
    nbytes = sum(fr.block_size(i) for i in blocks)
    return b"".join([fr.head, struct.pack("<iii", nbytes, min(fr.blocksize, nbytes), pos),
                     struct.pack(f"<{len(starts)}i", *starts) if table else b"", *data])


def pack(fr: Frame, blocks: list[int], data: list[bytes]) -> bytes:
    """The file kept for a partly downloaded chunk."""
    h = json.dumps({"nbytes": fr.nbytes, "blocksize": fr.blocksize, "blocks": blocks}).encode()
    return MAGIC + struct.pack("<I", len(h)) + h + build(fr, blocks, data)


def is_partial(raw: bytes) -> bool:
    return raw[:len(MAGIC)] == MAGIC


def take(src, ranges) -> bytes:
    """The uncompressed bytes of ``ranges`` (byte ranges of the whole chunk), joined. ``src``: a file or bytes, whole
    or partial. Only the blocks concerned are read and decoded. ValueError when a range was not downloaded."""
    if isinstance(src, (bytes, bytearray)):
        src = io.BytesIO(src)
    head = src.read(HEAD)
    base, have = 0, None
    if is_partial(head):
        size, = struct.unpack("<I", head[len(MAGIC):len(MAGIC) + 4])
        base = len(MAGIC) + 4 + size
        src.seek(len(MAGIC) + 4)
        d = json.loads(src.read(size))
        have = {b: k for k, b in enumerate(d["blocks"])}
        head = src.read(HEAD)
    if len(head) < table_end(head):
        src.seek(base)
        head = src.read(table_end(head))
    fr = parse(head)
    if have is None:
        whole, at = fr, {}
    else:  # numbered in the original chunk; ``at``: their place in this file
        whole, at = Frame(fr.flags, fr.head, d["nbytes"], d["blocksize"], 0, ()), have
    blocks = whole.blocks(ranges)
    gone = [b for b in blocks if at and b not in at]
    if gone:
        raise ValueError(f"blocks {gone[:5]} of the chunk were not downloaded")
    local = [at.get(b, b) for b in blocks]
    ext = fr.extents(local)
    data = []
    for k in local:
        a, b = ext[k]
        src.seek(base + a)
        x = src.read(b - a)
        if len(x) != b - a:
            raise ValueError("truncated chunk")
        data.append(x)
    buf = memoryview(numcodecs.Blosc().decode(build(whole, blocks, data)))
    place = {b: k for k, b in enumerate(blocks)}
    out = []
    for a, b in ranges:
        while a < b:  # neighbouring blocks of a range are neighbours in ``buf`` too
            i = a // whole.blocksize
            stop = min(b, (i + 1) * whole.blocksize)
            p = place[i] * whole.blocksize + a - i * whole.blocksize
            out.append(buf[p:p + stop - a])
            a = stop
    return b"".join(out)


async def fetch(client, url: str, ranges) -> bytes | None:
    """Download what ``take`` needs for ``ranges`` of the chunk at ``url``: a partial file, or the whole chunk when
    that is hardly more. None: the chunk is absent."""
    for _ in range(TRIES):
        try:
            return await _fetch(client, url, ranges)
        except Changed:
            continue
        except NotBlosc:
            break
    return await client.get(url)


async def _fetch(client, url: str, ranges) -> bytes | None:
    r = await client.get_range(url, 0, HEAD)
    if r is None:
        return None
    head, total, version = r
    if total is None or len(head) >= total:  # the whole object: it is small, or the server ignores ranges
        return head
    end = table_end(head)
    if len(head) < end:
        head += (await client.get_range(url, len(head), end, version))[0]
    fr = parse(head)
    if fr.cbytes != total:
        raise NotBlosc("the chunk is not one Blosc frame")
    blocks = fr.blocks(ranges)
    ext = fr.extents(blocks)
    spans = []
    for a, b in sorted(ext.values()):
        if spans and a - spans[-1][1] < JOIN:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    if sum(b - a for a, b in spans) > MAX_FRACTION * total:
        return await client.get(url)
    got = [(a, (await client.get_range(url, a, b, version))[0]) for a, b in spans]
    data = []
    for i in blocks:
        a, b = ext[i]
        s, x = next((s, x) for s, x in got if s <= a and b <= s + len(x))
        data.append(x[a - s:b - s])
    return pack(fr, blocks, data)
