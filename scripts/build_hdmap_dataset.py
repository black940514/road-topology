#!/usr/bin/env python3
"""mapeye DB 덤프 + HDMAP_INFO 덤프 → HD맵 투영 segmentation 데이터셋.

사용 예:
    python scripts/build_hdmap_dataset.py --selfcheck
    python scripts/build_hdmap_dataset.py \\
        --db-dump mapeye-db-busan-20261208_1744.tgz \\
        --hdmap-dump HDMAP_INFO.sql.gz \\
        --out data/hdmap_proj_v1

설계: docs/superpowers/specs/2026-12-14-hdmap-projection-dataset-design.md
투영 식은 mapeye 의 CameraProjectionUtils / Pinhole 과 같다.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import json
import pickle
import re
import shutil
import struct
import sys
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IGNORE = 255


# ── SQL 덤프 파서 ─────────────────────────────────────────────────────────
_ESC = {"n": "\n", "r": "\r", "t": "\t", "0": "\0", "b": "\b", "Z": "\x1a"}
# 문자열 | 0x16진수 | NULL | 숫자
_VALUE = re.compile(r"'([^'\\]*(?:\\.[^'\\]*)*)'|0x([0-9A-Fa-f]*)|(NULL)|([-+0-9.eE]+)")


def iter_rows(lines, table, keep=None):
    """mysqldump 의 INSERT 문에서 행을 꺼낸다.

    컬럼 목록이 있는 INSERT 는 dict, 없으면 list 를 낸다.
    keep 을 주면 그 컬럼만 담는다 (나머지 값은 버린다).
    """
    prefix = f"INSERT INTO `{table}`"
    for line in lines:
        if not line.startswith(prefix):
            continue
        at = line.find(" VALUES ")
        cols = re.findall(r"`(\w+)`", line[len(prefix):at]) or None
        pos = at + len(" VALUES ")
        while pos < len(line) and line[pos] == "(":
            pos += 1
            row = []
            while True:
                m = _VALUE.match(line, pos)
                if m is None:
                    raise ValueError(f"{table}: 값 파싱 실패 @ {pos}: {line[pos:pos + 40]!r}")
                s, hx, null, num = m.groups()
                if s is not None:
                    if "\\" in s:
                        s = re.sub(r"\\(.)", lambda e: _ESC.get(e.group(1), e.group(1)), s, flags=re.S)
                    row.append(s)
                elif hx is not None:
                    row.append(bytes.fromhex(hx))
                elif null:
                    row.append(None)
                else:
                    row.append(float(num) if any(c in num for c in ".eE") else int(num))
                pos = m.end()
                delim = line[pos]
                pos += 1
                if delim == ")":
                    break
            if cols is None:
                yield row
            else:
                d = dict(zip(cols, row))
                yield {k: d[k] for k in keep} if keep else d
            if pos < len(line) and line[pos] == ",":
                pos += 1


# ── geometry ──────────────────────────────────────────────────────────────
def parse_mysql_geom(blob):
    """MySQL 내부 geometry(SRID 4바이트 + WKB) → (n,2) 좌표 배열 목록.

    Polygon 은 외곽 링만 담는다.
    """
    parts = []

    def read(off):
        bo = "<" if blob[off] == 1 else ">"
        (gtype,) = struct.unpack_from(bo + "I", blob, off + 1)
        off += 5
        if gtype == 1:  # Point
            parts.append(np.frombuffer(blob, bo + "f8", 2, off).reshape(1, 2))
            return off + 16
        if gtype == 2:  # LineString
            (n,) = struct.unpack_from(bo + "I", blob, off)
            parts.append(np.frombuffer(blob, bo + "f8", 2 * n, off + 4).reshape(n, 2))
            return off + 4 + 16 * n
        if gtype == 3:  # Polygon
            (nrings,) = struct.unpack_from(bo + "I", blob, off)
            off += 4
            for i in range(nrings):
                (n,) = struct.unpack_from(bo + "I", blob, off)
                if i == 0:
                    parts.append(np.frombuffer(blob, bo + "f8", 2 * n, off + 4).reshape(n, 2))
                off += 4 + 16 * n
            return off
        if gtype in (4, 5, 6, 7):  # Multi*, GeometryCollection
            (n,) = struct.unpack_from(bo + "I", blob, off)
            off += 4
            for _ in range(n):
                off = read(off)
            return off
        raise ValueError(f"지원하지 않는 geometry 타입 {gtype}")

    read(4)
    return parts


def attach_z(parts, zs):
    """(n,2) 배열들에 고도를 붙여 (n,3) 로 만든다. 유효한 z 가 없으면 None."""
    z = np.array([np.nan if v is None else v for v in zs], float)
    if z.size == 0 or np.isnan(z).all():
        return None
    mean = float(np.nanmean(z))
    total = sum(len(p) for p in parts)
    out, off = [], 0
    for p in parts:
        # ponytail: 개수가 안 맞으면(구멍 있는 폴리곤 등) 평균 고도로 채운다. 노면은 국소적으로 평탄.
        zz = z[off:off + len(p)] if z.size == total else np.full(len(p), mean)
        out.append(np.column_stack([p, np.where(np.isnan(zz), mean, zz)]))
        off += len(p)
    return out


def selfcheck() -> None:
    # 1) SQL 덤프 파서
    line = (
        r"INSERT INTO `T` (`a`, `b`, `c`, `d`) VALUES "
        r"(1,'x\'y',NULL,0x0102),(-2.5,'{\"k\": \"v\"}','',0x00);"
    )
    rows = list(iter_rows([line, "-- comment"], "T"))
    assert rows == [
        {"a": 1, "b": "x'y", "c": None, "d": b"\x01\x02"},
        {"a": -2.5, "b": '{"k": "v"}', "c": "", "d": b"\x00"},
    ], rows
    assert list(iter_rows([line], "T", keep=("a",))) == [{"a": 1}, {"a": -2.5}]
    assert list(iter_rows(["INSERT INTO `U` VALUES (1,'a'),(2,'b');"], "U")) == [[1, "a"], [2, "b"]]
    assert list(iter_rows([line], "OTHER")) == []

    # 2) MySQL geometry (SRID 4바이트 + WKB)
    ls = struct.pack("<BII", 1, 2, 2) + struct.pack("<4d", 1, 2, 3, 4)
    mls = b"\0\0\0\0" + struct.pack("<BII", 1, 5, 1) + ls
    parts = parse_mysql_geom(mls)
    assert len(parts) == 1 and parts[0].tolist() == [[1, 2], [3, 4]]
    ring = struct.pack("<I", 4) + struct.pack("<8d", 0, 0, 1, 0, 1, 1, 0, 0)
    poly = b"\0\0\0\0" + struct.pack("<BII", 1, 3, 1) + ring
    parts = parse_mysql_geom(poly)
    assert parts[0].shape == (4, 2) and parts[0][2].tolist() == [1, 1]
    xyz = attach_z(parts, [5, 6, None, 5])
    assert xyz[0].shape == (4, 3) and xyz[0][1, 2] == 6 and not np.isnan(xyz[0]).any()
    assert attach_z(parts, [9.0])[0][:, 2].tolist() == [9.0] * 4  # 개수 불일치 → 평균
    assert attach_z(parts, []) is None

    print("selfcheck OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selfcheck", action="store_true", help="내장 점검만 실행")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
        return
    ap.error("--selfcheck 외의 실행은 아직 구현되지 않았습니다")


if __name__ == "__main__":
    main()
