import io
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile
import zlib

from apau_raincall.range_zip import HTTPPart, RangeProtocolError, RangeZipReader
from apau_raincall.u2_spec import PACKAGE_ROOT


def member_fixture(*, zip64=False):
    body = (b"independent take /" * 151) + bytes(range(256))
    name = b"field/sound.wav"
    crc = zlib.crc32(body)
    packed = zlib.compress(body)[2:-4]
    flags, method = 0, 8
    head = struct.pack("<4s5H3I2H", b"PK\x03\x04", 20, flags, method, 0, 0, crc,
                       len(packed), len(body), len(name), 0)
    data = b"PK\x07\x08" + head + name + packed
    split = len(data) // 2
    central_offset = len(data) - split
    if zip64:
        extra = struct.pack("<HHQQQI", 1, 28, len(body), len(packed), 4, 0)
        sz, compressed_sz, offset, disk_no = (0xffffffff, 0xffffffff, 0xffffffff, 0xffff)
    else:
        extra = b""
        sz, compressed_sz, offset, disk_no = (len(body), len(packed), 4, 0)
    central = struct.pack("<4s6H3I5H2I", b"PK\x01\x02", 45, 20, flags, method, 0, 0,
                          crc, compressed_sz, sz, len(name), len(extra), 0, disk_no, 0, 0, offset)
    directory = central + name + extra
    if zip64:
        end = struct.pack("<4sQ2H2I4Q", b"PK\x06\x06", 44, 45, 45, 1, 1, 1, 1,
                          len(directory), central_offset)
        end += struct.pack("<4sIQI", b"PK\x06\x07", 1, central_offset + len(directory), 2)
        end += struct.pack("<4s4H2IH", b"PK\x05\x06", 1, 1, 0xffff, 0xffff, 0xffffffff, 0xffffffff, 0)
    else:
        end = struct.pack("<4s4H2IH", b"PK\x05\x06", 1, 1, 1, 1, len(directory), central_offset, 0)
    return data[:split], data[split:] + directory + end, name.decode(), body


class Response(io.BytesIO):
    def __init__(self, payload, headers, status):
        super().__init__(payload)
        self.headers = headers
        self.status = status


class RangeZipTests(unittest.TestCase):
    def setUp(self):
        (PACKAGE_ROOT / "work").mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=PACKAGE_ROOT / "work")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_disks(self, first, last):
        parts = [self.root / "fixture.z01", self.root / "fixture.zip"]
        for file, data in zip(parts, (first, last)):
            file.write_bytes(data)
        return parts

    def test_read_deflate_member_across_part_boundary(self):
        first, last, name, expected = member_fixture()
        archive = RangeZipReader(self.write_disks(first, last))
        self.assertEqual(archive.members[name].disk_no, 0)
        self.assertEqual(archive.members[name].offset, 4)
        self.assertEqual(archive.read(name), expected)
        self.assertEqual([part["disk_no"] for part in archive.archive_parts], [0, 1])

    def test_zip64_disk_offset_size_and_locator(self):
        first, last, name, expected = member_fixture(zip64=True)
        archive = RangeZipReader(self.write_disks(first, last))
        self.assertEqual(archive.members[name].size, len(expected))
        self.assertEqual(archive.read(name), expected)

    def test_cross_part_corruption_is_rejected(self):
        first, last, name, _ = member_fixture()
        corrupted = last[:10] + bytes([last[10] ^ 0x80]) + last[11:]
        archive = RangeZipReader(self.write_disks(first, corrupted))
        with self.assertRaises(zipfile.BadZipFile):
            archive.read(name)

    def test_valid_archive_cannot_pass_wrong_crc(self):
        path = self.root / "wrong_crc.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as stream:
            stream.writestr("plain", b"source")
        changed = path.read_bytes().replace(b"source", b"wrong!")
        path.write_bytes(changed)
        with self.assertRaisesRegex(zipfile.BadZipFile, "CRC32"):
            RangeZipReader(path).read("plain")

    def test_single_archive_unicode_comments_and_methods(self):
        path = self.root / "plain.zip"
        with zipfile.ZipFile(path, "w") as stream:
            stream.comment = b"embedded PK\x05\x06 sentinel near end"
            for method in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA):
                stream.writestr(f"雨/{method}.txt", b"real bytes" * 19, compress_type=method)
        archive = RangeZipReader(path)
        for name in archive.members:
            self.assertEqual(archive.read(name), b"real bytes" * 19)

    def test_http_range_status_and_content_range_are_strict(self):
        target = "https://example.org/archive.zip"
        for status, content_range in [(200, "bytes 0-0/10"), (206, "bytes 1-1/10"),
                                      (206, "bytes 0-0/*"), (206, "bytes 0-0/0")]:
            with self.subTest(status=status, header=content_range):
                def opener(request, timeout):
                    self.assertEqual(request.headers["Range"], "bytes=0-0")
                    return Response(b"x", {"Content-Range": content_range}, status)
                with self.assertRaises(RangeProtocolError):
                    HTTPPart(target, version="immutable", opener=opener)

    def test_range_response_size_and_version_drift(self):
        target = "https://example.org/archive.zip"
        for headers, payload in [({"ETag": '"different"', "Content-Range": "bytes 1-2/10"}, b"xy"),
                                 ({"ETag": '"initial"', "Content-Range": "bytes 1-2/11"}, b"xy"),
                                 ({"ETag": '"initial"', "Content-Range": "bytes 1-2/10"}, b"x"),
                                 ({"ETag": '"initial"', "Content-Range": "bytes 1-2/10"}, b"xyz")]:
            with self.subTest(headers=headers, bytes=payload):
                def opener(request, timeout):
                    if request.headers["Range"] == "bytes=0-0":
                        return Response(b"x", {"ETag": '"initial"', "Content-Range": "bytes 0-0/10"}, 206)
                    self.assertEqual(request.headers["If-range"], '"initial"')
                    return Response(payload, headers, 206)
                part = HTTPPart(target, opener=opener, length=10, attempts=1)
                with self.assertRaises((RangeProtocolError, EOFError)):
                    part.read(1, 2)


if __name__ == "__main__":
    unittest.main()
