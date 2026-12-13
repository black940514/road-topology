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


# ── 카메라 (mapeye CameraProjectionUtils / Pinhole 과 같은 식) ────────────
@dataclass
class Camera:
    fov: float    # 세로 화각(도)
    pitch: float  # 도. 음수 = 아래를 봄
    yaw: float
    roll: float
    x: float      # UTM 동
    y: float      # UTM 북
    z: float      # 절대 고도
    w: int        # preset 영상 폭
    h: int        # preset 영상 높이

    def __post_init__(self):
        p, y, r = np.radians([self.pitch, self.yaw, self.roll])
        cp, sp, cy, sy, cr, sr = np.cos(p), np.sin(p), np.cos(y), np.sin(y), np.cos(r), np.sin(r)
        # R = Ry(yaw)·Rx(pitch)·Rz(roll): 카메라→월드(Three.js 축). 투영에는 전치를 쓴다.
        r_cw = np.array([
            [cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp],
            [cp * sr, cp * cr, -sp],
            [-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp],
        ])
        self.rwc = r_cw.T
        self.f = (self.h / 2) / np.tan(np.radians(self.fov) / 2)

    def to_cam(self, xyz):
        """UTM (n,3) → 카메라 공간 (n,3). 깊이 = -결과[:, 2]."""
        t = np.column_stack([xyz[:, 0] - self.x, xyz[:, 2] - self.z, -(xyz[:, 1] - self.y)])
        return t @ self.rwc.T

    def to_px(self, pc, out_w, out_h):
        """카메라 공간 (n,3) → 출력 영상 픽셀 (n,2). 깊이 ≤ 0 인 점은 inf/nan 이 된다."""
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = -pc[:, 2]
            u = self.f * pc[:, 0] / depth + self.w / 2
            v = -self.f * pc[:, 1] / depth + self.h / 2
        return np.column_stack([u / self.w * out_w, v / self.h * out_h])


# ── 래스터화 ──────────────────────────────────────────────────────────────
def densify(xyz, step=2.0):
    """꼭짓점 간격이 step(m) 이하가 되도록 선을 잘게 나눈다."""
    out = [xyz[:1]]
    for a, b in zip(xyz[:-1], xyz[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b[:2] - a[:2])) / step)))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.concatenate(out)


def draw_strip(mask, cam, xyz, half_w, value, max_range, near=1.0, min_px=1.0):
    """선을 지면 폭 2*half_w(m) 의 띠로 투영해 칠한다.

    조각 단위로 버리는 경우: 카메라 앞 near(m) 이내/뒤, max_range 밖, 투영 폭 < min_px.
    """
    pts = densify(xyz)
    if len(pts) < 2:
        return
    h, w = mask.shape
    d = pts[1:, :2] - pts[:-1, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    ok = length > 1e-6
    n3 = np.zeros((len(d), 3))
    n3[ok, 0] = -d[ok, 1] / length[ok] * half_w
    n3[ok, 1] = d[ok, 0] / length[ok] * half_w
    quads = np.stack([pts[:-1] + n3, pts[1:] + n3, pts[1:] - n3, pts[:-1] - n3], axis=1)  # (m,4,3)
    pc = cam.to_cam(quads.reshape(-1, 3))
    px = cam.to_px(pc, w, h).reshape(-1, 4, 2)
    depth = -pc[:, 2].reshape(-1, 4)
    mid = (pts[:-1, :2] + pts[1:, :2]) / 2
    with np.errstate(invalid="ignore"):
        keep = (
            ok
            & (np.hypot(mid[:, 0] - cam.x, mid[:, 1] - cam.y) <= max_range)
            & (depth >= near).all(axis=1)
            & (np.abs(px) < 1e5).all(axis=(1, 2))
        )
        width = np.maximum(
            np.linalg.norm(px[:, 0] - px[:, 3], axis=1), np.linalg.norm(px[:, 1] - px[:, 2], axis=1)
        )
        keep &= width >= min_px
    for q in np.round(px[keep]).astype(np.int32):
        cv2.fillConvexPoly(mask, q, int(value))


def draw_polygon(mask, cam, xyz, value, max_range, near=1.0):
    """작은 면(횡단보도)을 투영해 칠한다. 꼭짓점 하나라도 카메라 가까이/뒤면 그리지 않는다."""
    # ponytail: near 평면 클리핑 없음. 수 m 크기 면에는 충분하고, 큰 면(A3)을 쓰게 되면 클리핑 추가.
    h, w = mask.shape
    c = xyz[:, :2].mean(axis=0)
    if np.hypot(c[0] - cam.x, c[1] - cam.y) > max_range:
        return
    pc = cam.to_cam(xyz)
    if (-pc[:, 2] < near).any():
        return
    px = cam.to_px(pc, w, h)
    if not np.isfinite(px).all() or (np.abs(px) > 1e5).any():
        return
    cv2.fillPoly(mask, [np.round(px).astype(np.int32)], int(value))


def far_ignore(mask, cam, ground_z, max_range):
    """지면(고도 ground_z 평면)까지 거리가 max_range 를 넘는 픽셀을 IGNORE 로 바꾼다.

    지평선 위 픽셀은 건드리지 않는다 (하늘·원경 = background).
    """
    h, w = mask.shape
    u = (np.arange(w) + 0.5) / w * cam.w
    v = (np.arange(h) + 0.5) / h * cam.h
    uu, vv = np.meshgrid(u, v)
    ray_c = np.stack([(uu - cam.w / 2) / cam.f, -(vv - cam.h / 2) / cam.f, -np.ones_like(uu)], axis=-1)
    ray_w = ray_c @ cam.rwc  # 카메라→월드(동, 고도, -북)
    down = ray_w[..., 1] < -1e-9
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (ground_z - cam.z) / ray_w[..., 1]
        dist = k * np.hypot(ray_w[..., 0], ray_w[..., 2])
    mask[down & (dist > max_range)] = IGNORE


def h_error_px(cam, hjson, sample_xyz):
    """자세로 투영한 픽셀과 homographyMatrix(픽셀→UTM) 역변환 픽셀의 차이 중앙값.

    homography 가 없거나 화면 안 표본이 4개 미만이면 nan.
    """
    if not hjson or len(sample_xyz) == 0:
        return float("nan")
    hm = np.array(json.loads(hjson), float).reshape(3, 3)
    shift = np.array([[1, 0, -cam.x], [0, 1, -cam.y], [0, 0, 1.0]])  # UTM 큰 수를 빼서 역행렬 안정화
    try:
        hinv = np.linalg.inv(shift @ hm)
    except np.linalg.LinAlgError:
        return float("nan")
    pc = cam.to_cam(sample_xyz)
    front = -pc[:, 2] > 1.0
    px = cam.to_px(pc[front], cam.w, cam.h)
    inside = (px[:, 0] >= 0) & (px[:, 0] < cam.w) & (px[:, 1] >= 0) & (px[:, 1] < cam.h)
    if inside.sum() < 4:
        return float("nan")
    local = sample_xyz[front][inside, :2] - [cam.x, cam.y]
    q = np.column_stack([local, np.ones(len(local))]) @ hinv.T
    with np.errstate(divide="ignore", invalid="ignore"):
        q = q[:, :2] / q[:, 2:3]
    return float(np.nanmedian(np.linalg.norm(q - px[inside], axis=1)))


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

    # 3) 카메라: 북쪽을 수평으로 봄
    cam = Camera(fov=30, pitch=0, yaw=0, roll=0, x=1000, y=2000, z=10, w=720, h=480)
    f = 240 / np.tan(np.radians(15))
    pts = np.array([[1000, 2100, 10], [1010, 2100, 10], [1000, 2100, 0]], float)
    px = cam.to_px(cam.to_cam(pts), 720, 480)
    assert np.allclose(px, [[360, 240], [360 + f * 0.1, 240], [360, 240 + f * 0.1]]), px
    assert np.allclose(cam.to_px(cam.to_cam(pts), 1440, 960), px * 2)  # 출력 크기 배율
    assert (-cam.to_cam(np.array([[1000.0, 1900, 10]]))[:, 2] < 0).all()  # 남쪽 = 카메라 뒤

    # 4) 래스터화: 10m 높이에서 10도 내려다봄, 평지(z=0) 위 남북 직선
    cam = Camera(fov=30, pitch=-10, yaw=0, roll=0, x=1000, y=2000, z=10, w=720, h=480)
    line_xyz = np.array([[1000, 1950, 0], [1000, 2200, 0]], float)  # 카메라 뒤 50m ~ 앞 200m
    assert len(densify(line_xyz)) == 126
    mask = np.zeros((480, 720), np.uint8)
    draw_strip(mask, cam, line_xyz, 1.8, 1, 300, min_px=0)
    assert mask[470, 360] == 1 and mask[470, 5] == 0 and mask[10, 360] == 0
    draw_strip(mask, cam, line_xyz, 0.075, 2, 300)
    assert mask[470, 360] == 2
    square = np.array([[998, 2040, 0], [1002, 2040, 0], [1002, 2044, 0], [998, 2044, 0]], float)
    draw_polygon(mask, cam, square, 5, 300)
    assert (mask == 5).sum() > 0
    draw_polygon(mask, cam, square - [0, 100, 0], 4, 300)  # 카메라 뒤 → 그리지 않음
    assert (mask == 4).sum() == 0
    far_ignore(mask, cam, 0.0, 100)
    assert mask[143, 360] == IGNORE  # 지면 거리 약 150m
    assert mask[470, 360] == 2 and mask[10, 360] == 0  # 가까운 곳과 하늘은 그대로
    assert set(np.unique(mask).tolist()) <= {0, 1, 2, 5, IGNORE}

    # 5) homography 일관성
    gx, gy = np.meshgrid(np.arange(990, 1011, 5.0), np.arange(2030, 2151, 20.0))
    grid = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    hm, _ = cv2.findHomography(cam.to_px(cam.to_cam(grid), 720, 480), grid[:, :2])
    hjson = json.dumps(hm.ravel().tolist())
    assert h_error_px(cam, hjson, grid) < 0.5
    cam_yawed = Camera(fov=30, pitch=-10, yaw=5, roll=0, x=1000, y=2000, z=10, w=720, h=480)
    assert h_error_px(cam_yawed, hjson, grid) > 5
    assert np.isnan(h_error_px(cam, None, grid))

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
