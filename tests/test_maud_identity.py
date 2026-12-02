"""MAUD's identity reader on synthetic jars (MPD-05, MPD-64): version string and class digest, no Java, no MAUD.

The real ``Maud.jar`` of the ``maud`` env is checked in ``test_gateways_installed_engines.py`` (marker ``maud``).
"""
from __future__ import annotations

import hashlib
import struct
import zipfile

import pytest

from powderline.gateways.maud import identity

pytestmark = pytest.mark.maud_gen


def _utf8(text: str) -> bytes:
    raw = text.encode("utf-8")
    return b"\x01" + struct.pack(">H", len(raw)) + raw


def _class_file(*strings: str, extra: bytes = b"") -> bytes:
    """A class file whose constant pool holds ``strings`` (CONSTANT_Utf8), a long (two entries) and ``extra``."""
    entries = [_utf8(s) for s in strings] + [b"\x05" + struct.pack(">q", 7)]  # CONSTANT_Long: two pool slots
    count = len(strings) + 2 + 1 + (1 if extra else 0)  # extra: one more (malformed) entry
    pool = b"".join(entries) + extra
    return b"\xca\xfe\xba\xbe" + struct.pack(">HHH", 0, 65, count) + pool + b"\x00" * 8


def _jar(path, files: dict) -> str:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return str(path)


def test_version_read_from_the_revision_constant(tmp_path):
    jar = _jar(tmp_path / "Maud.jar", {identity.CONSTANTS_CLASS: _class_file("maudReleaseBuilt", "$Revision: 3.09 $",
                                                                             "java/lang/Object")})
    assert identity.maud_version(jar) == "3.09"


def test_another_version_string_is_read_as_written(tmp_path):
    """Must differ: a jar of another release gives its own string, exactly (no PEP 440 normalisation)."""
    jar = _jar(tmp_path / "Maud.jar", {identity.CONSTANTS_CLASS: _class_file("$Revision: 3.1 $")})
    assert identity.maud_version(jar) == "3.1"
    jar = _jar(tmp_path / "Maud2.jar", {identity.CONSTANTS_CLASS: _class_file("$Revision: 3.9 $")})
    assert identity.maud_version(jar) == "3.9" != "3.09"


@pytest.mark.parametrize("files, match", [
    ({"other/Thing.class": b"x"}, "not a MAUD jar"),
    ({identity.CONSTANTS_CLASS: _class_file("no revision here")}, "found 0"),
    ({identity.CONSTANTS_CLASS: _class_file("$Revision: 3.09 $", "$Revision: 3.08 $")}, "found 2"),
    ({identity.CONSTANTS_CLASS: b"not a class"}, "not a Java class file"),
    ({identity.CONSTANTS_CLASS: _class_file("x", extra=b"\x63\x00")}, "unknown constant-pool tag"),
])
def test_a_jar_that_is_not_maud_is_an_identity_error(tmp_path, files, match):
    """Never a KeyError or struct.error: an IdentityError that says why."""
    jar = _jar(tmp_path / "Maud.jar", files)
    with pytest.raises(identity.IdentityError, match=match):
        identity.maud_version(jar)


def test_a_file_that_is_not_a_jar_is_an_identity_error(tmp_path):
    bad = tmp_path / "Maud.jar"
    bad.write_bytes(b"not a zip")
    with pytest.raises(identity.IdentityError, match="cannot be read as a jar"):
        identity.maud_version(bad)
    with pytest.raises(identity.IdentityError, match="cannot be read as a jar"):
        identity.class_digest(bad)


def test_class_digest_is_the_documented_sha256(tmp_path):
    files = {"b/B.class": b"bee", "a/A.class": b"ay", "META-INF/MANIFEST.MF": b"Built-By: someone\n"}
    jar = _jar(tmp_path / "Maud.jar", files)
    h = hashlib.sha256()
    for name in ("a/A.class", "b/B.class"):  # sorted names, classes only
        h.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    assert identity.class_digest(jar) == (h.hexdigest(), 2)


def test_class_digest_ignores_the_manifest_and_follows_every_class_byte(tmp_path):
    base = {"a/A.class": b"ay", "META-INF/MANIFEST.MF": b"Built-By: one\n"}
    d0 = identity.class_digest(_jar(tmp_path / "0.jar", base))
    d1 = identity.class_digest(_jar(tmp_path / "1.jar", {**base, "META-INF/MANIFEST.MF": b"Built-By: two\n"}))
    d2 = identity.class_digest(_jar(tmp_path / "2.jar", {**base, "a/A.class": b"az"}))
    assert d0 == d1 and d0 != d2


def test_jar_identity_needs_maud_jar(tmp_path):
    with pytest.raises(identity.IdentityError, match="no Maud.jar"):
        identity.jar_identity(tmp_path)
    _jar(tmp_path / "Maud.jar", {identity.CONSTANTS_CLASS: _class_file("$Revision: 3.09 $")})
    info = identity.jar_identity(tmp_path)
    assert info["version"] == "3.09" and info["classes"] == 1 and len(info["class_digest"]) == 64
