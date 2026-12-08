"""Read selected, CRC-verified ZIP members using disk-relative byte ranges."""

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import http.client
from pathlib import Path
import re
import struct
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile
import zlib

_CONTENT_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)", re.IGNORECASE)
_END = struct.Struct("<4s4H2IH")
_LOCATOR = struct.Struct("<4sIQI")
_END64 = struct.Struct("<4sQ2H2I4Q")
_CENTRAL = struct.Struct("<4s6H3I5H2I")
_LOCAL = struct.Struct("<4s5H3I2H")
_U16_MAX, _U32_MAX = 65535, 4294967295


class RangeProtocolError(OSError):
    """The server did not deliver the exact requested bytes and archive version."""


class HTTPPart:
    def __init__(self, url, *, version=None, length=None, opener=urlopen, timeout=35, attempts=4):
        self.url, self.version, self.expected_length = url, version, length
        self.opener, self.timeout, self.attempts = opener, timeout, attempts
        self.length = self.etag = self.last_modified = None
        self.read(0, 1)
        if not (self.etag or self.last_modified or self.version):
            raise RangeProtocolError(f"Missing archive version for {url}")

    @property
    def evidence(self):
        return {"url": self.url, "content_length": self.length,
                "etag_or_version": self.etag or self.version or self.last_modified,
                "upstream_version": self.version, "last_modified": self.last_modified}

    def _request(self, start, count):
        end = start + count - 1
        headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                   "User-Agent": "APAU-RainCall/0.1 (audio dataset research)"}
        validator = self.etag if self.etag and not self.etag.startswith("W/") else self.last_modified
        if validator:
            headers["If-Range"] = validator
        with self.opener(Request(self.url, headers=headers), timeout=self.timeout) as response:
            match = _CONTENT_RANGE.fullmatch(response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise RangeProtocolError(f"Expected HTTP 206 with Content-Range for {self.url}")
            lo, hi, total = map(int, match.groups())
            if (lo, hi) != (start, end) or hi >= total:
                raise RangeProtocolError(f"Unexpected Content-Range {match[0]!r}")
            if any(size is not None and size != total for size in (self.length, self.expected_length)):
                raise RangeProtocolError(f"Archive length changed for {self.url}")
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            declared = response.headers.get("Content-Length")
            if encoding != "identity" or (declared is not None and declared != str(count)):
                raise RangeProtocolError(f"Invalid encoding or Content-Length for {self.url}")
            etag = response.headers.get("ETag")
            modified = response.headers.get("Last-Modified")
            if self.length is not None and (etag, modified) != (self.etag, self.last_modified):
                raise RangeProtocolError(f"Archive validator changed for {self.url}")
            body = response.read(count + 1)
            if len(body) != count:
                raise EOFError(f"Range body has {len(body)} bytes, expected {count}")
            self.length, self.etag, self.last_modified = total, etag, modified
            return body

    def read(self, start, count):
        if start < 0 or count < 1 or (self.length is not None and start + count > self.length):
            raise ValueError("Range outside archive disk")
        for attempt in range(self.attempts):
            delay = .5 * 2 ** attempt
            try:
                return self._request(start, count)
            except RangeProtocolError:
                raise
            except HTTPError as error:
                error.close()
                if error.code not in {408, 429} and not 500 <= error.code < 600:
                    raise
                if attempt + 1 == self.attempts:
                    raise
                retry = error.headers.get("Retry-After", "")
                if error.code == 429 and retry.isdecimal():
                    delay = min(60, max(delay, int(retry)))
            except (URLError, OSError, EOFError, http.client.HTTPException):
                if attempt + 1 == self.attempts:
                    raise
            time.sleep(delay)

    def read_chunks(self, start, count):
        chunk_size = 512 * 1024
        if count <= 2 * chunk_size:
            return self.read(start, count)
        offsets = range(start, start + count, chunk_size)
        with ThreadPoolExecutor(max_workers=5) as pool:
            return b"".join(pool.map(lambda offset: self.read(offset, min(chunk_size, start + count - offset)),
                                     offsets))


class LocalPart:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.length = self.path.stat().st_size

    def read(self, start, count):
        with self.path.open("rb") as stream:
            stream.seek(start)
            body = stream.read(count)
        if len(body) != count:
            raise zipfile.BadZipFile(f"Truncated ZIP disk {self.path}")
        return body

    @property
    def evidence(self):
        return {"url": self.path.as_uri(), "content_length": self.length,
                "etag_or_version": f"local-mtime-ns:{self.path.stat().st_mtime_ns}"}


@dataclass(frozen=True)
class ZipMember:
    path: str
    disk_no: int
    offset: int
    size: int
    compressed_size: int
    crc32: int
    method: int
    flags: int


def _zip64(extra, size, compressed_size, offset, disk_no):
    values = (size, compressed_size, offset, disk_no)
    maxima = (_U32_MAX, _U32_MAX, _U32_MAX, _U16_MAX)
    if all(value != maximum for value, maximum in zip(values, maxima)):
        return values
    cursor = 0
    while cursor + 4 <= len(extra):
        tag, length = struct.unpack_from("<HH", extra, cursor)
        cursor += 4
        block = extra[cursor:cursor + length]
        if len(block) != length:
            break
        if tag == 1:
            fields = []
            index = 0
            for value, maximum, fmt in zip(values, maxima, ("<Q", "<Q", "<Q", "<I")):
                if value == maximum:
                    if index + struct.calcsize(fmt) > len(block):
                        raise zipfile.BadZipFile("Truncated ZIP64 extra field")
                    value, = struct.unpack_from(fmt, block, index)
                    index += struct.calcsize(fmt)
                fields.append(value)
            return tuple(fields)
        cursor += length
    raise zipfile.BadZipFile("Missing ZIP64 extra field")


class RangeZipReader:
    """Open one ZIP or the ordered list of its split disks, ending in .zip."""

    def __init__(self, parts):
        if isinstance(parts, (str, Path)):
            parts = [parts]
        self.parts = tuple(self._part(part) for part in parts)
        if not self.parts or any(part.length < 1 for part in self.parts):
            raise zipfile.BadZipFile("Empty ZIP disk list or ZIP disk")
        self.starts = [0]
        for part in self.parts:
            self.starts.append(self.starts[-1] + part.length)
        self.members = self._read_directory()

    @staticmethod
    def _part(part):
        if hasattr(part, "evidence"):
            return part
        if isinstance(part, str) and part.startswith(("http://", "https://")):
            return HTTPPart(part)
        return LocalPart(part)

    @property
    def archive_parts(self):
        return [dict(part.evidence, disk_no=disk) for disk, part in enumerate(self.parts)]

    def _position(self, disk, offset):
        if not 0 <= disk < len(self.parts) or not 0 <= offset < self.parts[disk].length:
            raise zipfile.BadZipFile(f"Invalid disk-relative offset {disk}:{offset}")
        return self.starts[disk] + offset

    def _bytes(self, position, count):
        if position < 0 or count < 0 or position + count > self.starts[-1]:
            raise zipfile.BadZipFile("Read outside ZIP disks")
        chunks = []
        while count:
            disk = bisect_right(self.starts, position) - 1
            size = min(count, self.starts[disk + 1] - position)
            part = self.parts[disk]
            read = part.read_chunks if isinstance(part, HTTPPart) else part.read
            chunks.append(read(position - self.starts[disk], size))
            position += size
            count -= size
        return b"".join(chunks)

    def _ending(self):
        end = self.starts[-1]
        tail_size = min(end, _END.size + _U16_MAX + _LOCATOR.size)
        tail = self._bytes(end - tail_size, tail_size)
        cursor = len(tail)
        while (cursor := tail.rfind(b"PK\x05\x06", 0, cursor)) >= 0:
            if cursor + _END.size > len(tail):
                continue
            _, disk, start_disk, count_on_disk, count, size, offset, comment = _END.unpack_from(tail, cursor)
            if cursor + _END.size + comment != len(tail):
                continue
            end_position = end - tail_size + cursor
            locator = tail[max(0, cursor - _LOCATOR.size):cursor]
            if locator.startswith(b"PK\x06\x07") and len(locator) == _LOCATOR.size:
                _, disk64, offset64, disks = _LOCATOR.unpack(locator)
                if disks != len(self.parts):
                    raise zipfile.BadZipFile("ZIP64 locator disk count mismatch")
                end_position = self._position(disk64, offset64)
                prefix = self._bytes(end_position, _END64.size)
                signature, record_size, _, _, disk, start_disk, count_on_disk, count, size, offset = _END64.unpack(prefix)
                if (signature != b"PK\x06\x06" or record_size < 44 or
                        end_position + 12 + record_size != end - tail_size + cursor - _LOCATOR.size):
                    raise zipfile.BadZipFile("Invalid ZIP64 ending")
            elif (disk == _U16_MAX or start_disk == _U16_MAX or size == _U32_MAX or
                  offset == _U32_MAX):
                raise zipfile.BadZipFile("Missing ZIP64 locator")
            if disk != len(self.parts) - 1 or count_on_disk > count:
                raise zipfile.BadZipFile("ZIP ending disk count mismatch")
            return start_disk, offset, size, count, end_position
        raise zipfile.BadZipFile("Missing ZIP End of Central Directory")

    def _read_directory(self):
        disk, offset, size, count, end = self._ending()
        start = self._position(disk, offset) if size else self.starts[disk] + offset
        if start + size > end or count * _CENTRAL.size > size:
            raise zipfile.BadZipFile("Invalid central directory size or entry count")
        directory = self._bytes(start, size)
        self.directory_start = start
        members = {}
        cursor = 0
        for _ in range(count):
            if cursor + _CENTRAL.size > size:
                raise zipfile.BadZipFile("Truncated central directory")
            (signature, _, _, flags, method, _, _, crc, packed, plain, name_len, extra_len,
             comment_len, disk_no, _, _, offset) = _CENTRAL.unpack_from(directory, cursor)
            if signature != b"PK\x01\x02":
                raise zipfile.BadZipFile("Invalid central directory signature")
            cursor += _CENTRAL.size
            name_end = cursor + name_len
            extra_end = name_end + extra_len
            if extra_end + comment_len > size:
                raise zipfile.BadZipFile("Truncated central directory entry")
            name = directory[cursor:name_end].decode("utf-8" if flags & 0x800 else "cp437")
            plain, packed, offset, disk_no = _zip64(directory[name_end:extra_end], plain, packed, offset, disk_no)
            if name in members or self._position(disk_no, offset) + _LOCAL.size + packed > start:
                raise zipfile.BadZipFile(f"Duplicate ZIP name or invalid member span: {name}")
            members[name] = ZipMember(name, disk_no, offset, plain, packed, crc, method, flags)
            cursor = extra_end + comment_len
        if cursor != size:
            residue = directory[cursor:]
            if (len(residue) < 6 or residue[:4] != b"PK\x05\x05" or
                    struct.unpack_from("<H", residue, 4)[0] != len(residue) - 6):
                raise zipfile.BadZipFile("Unexpected bytes in central directory")
        return members

    def read(self, name):
        member = self.members[name]
        if member.flags & 0x2041:
            raise zipfile.BadZipFile(f"Encrypted ZIP member: {name}")
        start = self._position(member.disk_no, member.offset)
        head_size = min(self.directory_start - start, _LOCAL.size + 1024 + member.compressed_size)
        data = self._bytes(start, head_size)
        sig, _, flags, method, _, _, local_crc, packed, plain, name_len, extra_len = _LOCAL.unpack_from(data)
        if sig != b"PK\x03\x04" or (flags, method) != (member.flags, member.method):
            raise zipfile.BadZipFile(f"Local ZIP header mismatch: {name}")
        begin = _LOCAL.size + name_len + extra_len
        stop = begin + member.compressed_size
        if start + stop > self.directory_start:
            raise zipfile.BadZipFile(f"Member exceeds ZIP data area: {name}")
        if stop > len(data):
            data += self._bytes(start + len(data), stop - len(data))
        filename = data[_LOCAL.size:_LOCAL.size + name_len].decode("utf-8" if flags & 0x800 else "cp437")
        if filename != name:
            raise zipfile.BadZipFile(f"Local ZIP name mismatch: {name}")
        if not flags & 8:
            plain, packed, _, _ = _zip64(data[_LOCAL.size + name_len:begin], plain, packed, 0, 0)
            if (plain, packed, local_crc) != (member.size, member.compressed_size, member.crc32):
                raise zipfile.BadZipFile(f"Local ZIP lengths or CRC mismatch: {name}")
        compressed = data[begin:stop]
        if method == zipfile.ZIP_STORED:
            payload = compressed
        elif method in {zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA}:
            decoder = zipfile._get_decompressor(method)
            try:
                payload = decoder.decompress(compressed)
            except (zlib.error, OSError, EOFError, ValueError) as error:
                raise zipfile.BadZipFile(f"Invalid compressed ZIP data: {name}") from error
            if not decoder.eof or getattr(decoder, "unused_data", b""):
                raise zipfile.BadZipFile(f"Incomplete or extraneous compressed ZIP data: {name}")
        else:
            raise NotImplementedError(f"ZIP compression method {method}: {name}")
        if len(payload) != member.size or zlib.crc32(payload) != member.crc32:
            raise zipfile.BadZipFile(f"CRC32 or decoded length mismatch: {name}")
        return payload
