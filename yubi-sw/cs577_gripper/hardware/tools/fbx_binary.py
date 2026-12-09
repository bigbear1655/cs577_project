# -*- coding: utf-8 -*-
"""Minimal reader for binary FBX files (enough for meshes and node transforms).

    nodes = read("model.fbx")          # list of Node(name, props, children)
"""
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    name: str
    props: list
    children: list = field(default_factory=list)

    def find(self, name):
        return next((c for c in self.children if c.name == name), None)

    def find_all(self, name):
        return [c for c in self.children if c.name == name]


_ARRAY = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "<i1"}
_SCALAR = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}


def _prop(buf, pos):
    code = chr(buf[pos])
    pos += 1
    if code in _SCALAR:
        fmt = _SCALAR[code]
        return struct.unpack_from(fmt, buf, pos)[0], pos + struct.calcsize(fmt)
    if code in _ARRAY:
        length, encoding, size = struct.unpack_from("<III", buf, pos)
        pos += 12
        raw = buf[pos:pos + size]
        if encoding == 1:
            raw = zlib.decompress(raw)
        return np.frombuffer(raw, dtype=_ARRAY[code], count=length), pos + size
    if code in "SR":
        (size,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        raw = bytes(buf[pos:pos + size])
        return (raw.decode("utf-8", "replace") if code == "S" else raw), pos + size
    raise ValueError(f"unknown FBX property type {code!r} at {pos - 1}")


def _node(buf, pos, wide):
    if wide:
        end, count, _, name_len = struct.unpack_from("<QQQB", buf, pos)
        pos += 25
    else:
        end, count, _, name_len = struct.unpack_from("<IIIB", buf, pos)
        pos += 13
    if end == 0:
        return None, pos
    name = bytes(buf[pos:pos + name_len]).decode("ascii", "replace")
    pos += name_len
    props = []
    for _ in range(count):
        value, pos = _prop(buf, pos)
        props.append(value)
    node = Node(name, props)
    while pos < end:
        child, pos = _node(buf, pos, wide)
        if child is None:
            break
        node.children.append(child)
    return node, end


def read(path):
    buf = memoryview(open(path, "rb").read())
    if bytes(buf[:20]) != b"Kaydara FBX Binary  ":
        raise ValueError(f"{path}: not a binary FBX")
    (version,) = struct.unpack_from("<I", buf, 23)
    wide = version >= 7500
    pos, nodes = 27, []
    while pos < len(buf):
        node, pos = _node(buf, pos, wide)
        if node is None:
            break
        nodes.append(node)
    return nodes


def properties70(node):
    """{name: tuple(values)} from a node's Properties70 block."""
    block = node.find("Properties70") if node else None
    out = {}
    for p in (block.find_all("P") if block else []):
        out[p.props[0]] = tuple(p.props[4:])
    return out
