"""Clear the executable-stack flag (PT_GNU_STACK PF_X) on ELF64 shared objects, in place.

glibc >= 2.41 refuses to dlopen a library that asks for an executable stack ("cannot enable executable stack as
shared object requires: Invalid argument"). Old wheels such as torch 1.11 (pinned by openpi's LIBERO example) carry
the flag although they do not need it. This is what `patchelf --clear-execstack` does.

    python scripts/clear_execstack.py FILE.so [...]
"""

import struct
import sys

PT_GNU_STACK = 0x6474E551
PF_X = 0x1


def clear(path: str) -> bool:
    with open(path, "r+b") as f:
        ident = f.read(16)
        if ident[:4] != b"\x7fELF" or ident[4] != 2 or ident[5] != 1:
            raise ValueError(f"{path}: not a little-endian ELF64 file")
        f.seek(0x20)
        (phoff,) = struct.unpack("<Q", f.read(8))
        f.seek(0x36)
        phentsize, phnum = struct.unpack("<HH", f.read(4))
        for i in range(phnum):
            off = phoff + i * phentsize
            f.seek(off)
            p_type, p_flags = struct.unpack("<II", f.read(8))
            if p_type == PT_GNU_STACK:
                if not p_flags & PF_X:
                    return False
                f.seek(off + 4)
                f.write(struct.pack("<I", p_flags & ~PF_X))
                return True
    return False


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(("cleared " if clear(p) else "unchanged ") + p)
