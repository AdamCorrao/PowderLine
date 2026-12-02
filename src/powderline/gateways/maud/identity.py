"""MAUD's identity read from its jar, without starting Java (MPD-05, MPD-26, MPD-64).

- **Version**: MAUD keeps its release as the constant ``$Revision: 3.09 $``
  (``maudReleaseBuilt``) in ``it/unitn/ing/rista/util/Constants.class``; it is read
  from the class file's constant pool (JVM specification, section 4.4). MAUD's
  versions are decimals that PEP 440 misorders (``3.09`` normalises to ``3.9``), so
  they are compared only as exact strings (MPD-38).
- **Class digest**: SHA-256 over the sorted names of the ``.class`` entries of
  ``Maud.jar``, each name followed by a NUL byte and the raw 32-byte SHA-256 of the
  entry. Only class files count: a jar's manifest and build-number file differ
  between any two builds of the same source (MQ-60, MQ-68).

Stdlib only; engine-free.
"""
from __future__ import annotations

import hashlib
import struct
import zipfile
from pathlib import Path

#: The class holding MAUD's release string.
CONSTANTS_CLASS = "it/unitn/ing/rista/util/Constants.class"
_REVISION_PREFIX = "$Revision: "
_REVISION_SUFFIX = " $"

#: Bytes taken by each fixed-length constant-pool entry after its tag (JVM specification 4.4).
_CONSTANT_SIZES = {3: 4, 4: 4, 5: 8, 6: 8, 7: 2, 8: 2, 9: 4, 10: 4, 11: 4, 12: 4, 15: 3, 16: 2, 17: 4, 18: 4,
                   19: 2, 20: 2}


class IdentityError(ValueError):
    """A jar that is not a MAUD jar PowderLine can identify."""


def _utf8_constants(data: bytes) -> list[str]:
    """The ``CONSTANT_Utf8`` strings of a class file's constant pool."""
    if data[:4] != b"\xca\xfe\xba\xbe":
        raise IdentityError("not a Java class file")
    count = struct.unpack_from(">H", data, 8)[0]
    pos, index, found = 10, 1, []
    while index < count:
        tag = data[pos]
        pos += 1
        if tag == 1:
            length = struct.unpack_from(">H", data, pos)[0]
            pos += 2
            found.append(data[pos:pos + length].decode("utf-8", errors="replace"))
            pos += length
        elif tag in _CONSTANT_SIZES:
            pos += _CONSTANT_SIZES[tag]
            if tag in (5, 6):  # a long or a double takes two entries
                index += 1
        else:
            raise IdentityError(f"unknown constant-pool tag {tag} at entry {index}")
        index += 1
    return found


def maud_version(jar) -> str:
    """MAUD's version as written in ``Maud.jar`` (e.g. ``"3.09"``).

    Raises :class:`IdentityError` when the jar cannot be read, has no ``Constants.class``,
    or holds no single ``$Revision: X $`` string.
    """
    try:
        with zipfile.ZipFile(jar) as z:
            data = z.read(CONSTANTS_CLASS)
    except KeyError:
        raise IdentityError(f"{jar}: no {CONSTANTS_CLASS}; not a MAUD jar") from None
    except (OSError, zipfile.BadZipFile) as exc:
        raise IdentityError(f"{jar}: cannot be read as a jar ({exc})") from exc
    try:
        strings = _utf8_constants(data)
    except (IdentityError, struct.error, IndexError) as exc:
        raise IdentityError(f"{jar}: {CONSTANTS_CLASS} cannot be read ({exc})") from None
    found = [s for s in strings if s.startswith(_REVISION_PREFIX) and s.endswith(_REVISION_SUFFIX)]
    if len(found) != 1:
        raise IdentityError(f"{jar}: expected one '$Revision: X $' string in {CONSTANTS_CLASS}, found {len(found)}")
    return found[0][len(_REVISION_PREFIX):-len(_REVISION_SUFFIX)].strip()


def class_digest(jar) -> tuple[str, int]:
    """``(hex digest, number of classes)`` of a jar's class files (the definition above)."""
    try:
        with zipfile.ZipFile(jar) as z:
            names = sorted(n for n in z.namelist() if n.endswith(".class"))
            h = hashlib.sha256()
            for name in names:
                h.update(name.encode("utf-8") + b"\0" + hashlib.sha256(z.read(name)).digest())
    except (OSError, zipfile.BadZipFile) as exc:
        raise IdentityError(f"{jar}: cannot be read as a jar ({exc})") from exc
    return h.hexdigest(), len(names)


def jar_identity(lib_dir) -> dict:
    """``{"lib", "jar", "version", "class_digest", "classes"}`` of the ``Maud.jar`` in ``lib_dir``."""
    jar = Path(lib_dir) / "Maud.jar"
    if not jar.is_file():
        raise IdentityError(f"{lib_dir}: no Maud.jar")
    digest, classes = class_digest(jar)
    return {"lib": str(Path(lib_dir)), "jar": str(jar), "version": maud_version(jar), "class_digest": digest,
            "classes": classes}
