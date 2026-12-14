#!/usr/bin/env python3
"""mapeye DB 덤프 + HDMAP_INFO 덤프 → HD맵 투영 segmentation 데이터셋.

사용 예:
    python scripts/build_hdmap_dataset.py --selfcheck
    python scripts/build_hdmap_dataset.py \\
        --db-dump mapeye-db-busan-20261208_1744.tgz \\
        --hdmap-dump HDMAP_INFO.sql.gz \\
        --out data/hdmap_proj_v2
    python scripts/build_hdmap_dataset.py --import-cvat annotations.xml --out data/hdmap_proj_v2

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
import tempfile
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import hdmap_cvat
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
        if keep and cols is None:
            raise ValueError(f"{table}: keep 을 줬지만 INSERT 에 컬럼 목록이 없습니다")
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


def draw_strip(mask, cam, xyz, half_w, value, max_range, near=1.0, min_px=1.0, right_w=None):
    """선을 지면 띠로 투영해 칠한다. 폭은 진행방향 왼쪽 half_w(m), 오른쪽 right_w(m, 기본 half_w).

    조각 단위로 버리는 경우: 카메라 앞 near(m) 이내/뒤, max_range 밖, 투영 폭 < min_px.
    반환: (잘게 나눈 중심선 점 (n,3), 실제로 칠한 조각 bool (n-1,)).
    """
    right_w = half_w if right_w is None else right_w
    pts = densify(xyz)
    if len(pts) < 2:
        return pts, np.zeros(0, bool)
    h, w = mask.shape
    d = pts[1:, :2] - pts[:-1, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    ok = length > 1e-6
    n3 = np.zeros((len(d), 3))  # 진행방향 왼쪽 단위 법선
    n3[ok, 0] = -d[ok, 1] / length[ok]
    n3[ok, 1] = d[ok, 0] / length[ok]
    left, right = n3 * half_w, n3 * right_w
    quads = np.stack([pts[:-1] + left, pts[1:] + left, pts[1:] - right, pts[:-1] - right], axis=1)  # (m,4,3)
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
    return pts, keep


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


def drawn_runs(uv, keep, mask, drawn_as=None, step=0.5, bridge_px=3.0):
    """중심선 화면 좌표 uv (n,2) 에서 polyline 으로 낼 연속 구간 목록.

    draw_strip 이 칠한 조각(keep)만 화면 사각형으로 자른 뒤, step(px) 간격 점마다 마스크를 보고
    IGNORE 가 아니고 (drawn_as 를 주면) 그 클래스 마스크를 3×3 팽창한 자리이며 다른 선 클래스가 아닌 점만 남긴다.
    경계에서 선을 자르므로 가운데만 무효인 선분은 둘로 나뉘고, 한쪽 끝만 무효면 유효한 쪽이 남는다.
    bridge_px 미만으로 끊긴 구간은 그 안에 IGNORE·다른 선 클래스가 없으면 이어 붙인다 (원거리 1 px 선의 반올림 끊김).
    구간 점 = 원래 꼭짓점 + 화면 경계 교점 + 유효 구간 경계 점 (경계 점이 앞 점과 1 px 미만이면 생략).
    """
    h, w = mask.shape
    hard = mask == IGNORE  # 이어 붙이지도 않는 자리
    if drawn_as is None:
        good_px = ~hard
    else:
        hard = hard | np.isin(mask, [c for c in (LANE_MARKING, STOP_LINE) if c not in drawn_as])
        own = cv2.dilate(np.isin(mask, drawn_as).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        good_px = own & ~hard

    chunks, cur = [], None  # 화면 안에서 끊김 없이 이어진 표본 점들: [점 목록, 꼭짓점 여부 목록]
    with np.errstate(invalid="ignore"):
        fin = np.isfinite(uv).all(axis=1) & (np.abs(uv) < 1e5).all(axis=1)
    for i in range(len(uv) - 1):
        a, b = uv[i], uv[i + 1]
        s = hdmap_cvat._clip_seg(a, b, w - 1, h - 1) if keep[i] and fin[i] and fin[i + 1] else None
        if s is None or not np.array_equal(s[0], a):  # 그리지 않은 조각 또는 화면 밖에서 들어옴
            cur = None
        if s is None:
            continue
        p, q = s
        n = max(1, int(np.ceil(np.hypot(*(q - p)) / step)))
        pts = p + (q - p) * np.linspace(0, 1, n + 1)[:, None]
        vert = np.zeros(n + 1, bool)
        vert[[0, -1]] = True
        if cur is None:
            cur = [[pts], [vert]]
            chunks.append(cur)
        else:  # 앞 선분 끝점과 같은 점은 한 번만
            cur[0].append(pts[1:])
            cur[1].append(vert[1:])
        if not np.array_equal(q, b):  # 화면 밖으로 나감
            cur = None

    runs = []
    for pts_l, vert_l in chunks:
        pts, vert = np.concatenate(pts_l), np.concatenate(vert_l)
        r = np.round(pts).astype(np.int64)
        good, soft = good_px[r[:, 1], r[:, 0]], ~hard[r[:, 1], r[:, 0]]
        idx = np.flatnonzero(good)
        for g0, g1 in zip(idx[:-1], idx[1:]):  # 유효 점 사이의 짧은 끊김을 메운다
            if 1 < g1 - g0 and (g1 - g0 - 1) * step < bridge_px and soft[g0:g1].all():
                good[g0:g1] = True
        run = None
        for j in range(len(pts) + 1):
            if j < len(pts) and good[j]:
                if run is None:
                    run = [pts[j]]
                elif vert[j]:
                    run.append(pts[j])
            elif run is not None:  # 유효 → 무효: 마지막 유효 점에서 자른다
                if np.hypot(*(pts[j - 1] - run[-1])) >= 1.0:
                    run.append(pts[j - 1])
                if len(run) >= 2:
                    runs.append(np.array(run))
                run = None
    return runs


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


# ── 클래스 매핑 ───────────────────────────────────────────────────────────
# semantic (masks): 서로 겹치지 않는 클래스
ROAD_UNKNOWN = 1
APPROACH = (2, 3, 4)  # 카메라로 다가오는 링크: laneNo 1 / 2 / 3 이상
RECEDE = (5, 6, 7)    # 카메라에서 멀어지는 링크
LANE_MARKING, STOP_LINE, CROSSWALK = 8, 9, 10
ROAD_CLASSES = range(1, 11)  # 도로 계열 (road_frac 필터)
SEMANTIC_NAMES = {
    0: "background", 1: "road_unknown", 2: "approach_lane1", 3: "approach_lane2", 4: "approach_lane3plus",
    5: "recede_lane1", 6: "recede_lane2", 7: "recede_lane3plus", 8: "lane_marking", 9: "stop_line",
    10: "crosswalk", IGNORE: "ignore",
}
B2_KIND_CLASS = {"501": LANE_MARKING, "503": LANE_MARKING, "506": LANE_MARKING, "530": STOP_LINE}
B2_WIDTH_M = {LANE_MARKING: 0.15, STOP_LINE: 0.40}
CROSSWALK_KIND = "5321"
DEFAULT_HALF_LANE_M = 1.8
MAX_LANE_NO = 90  # laneNo 90 이상은 일반 차로가 아니다 (mapeye MergeDivergeLaneService.MAX_LANE_NO)

# zone (zones): 서로 겹칠 수 있는 영역, 비트마스크
DETECTION_AREA, SIGNAL_WAIT, MERGE, DIVERGE = 1, 2, 4, 8
ZONE_NAMES = {DETECTION_AREA: "detection_area", SIGNAL_WAIT: "signal_wait", MERGE: "merge", DIVERGE: "diverge"}
LANE_HALF_M = 1.75             # mapeye A2Road.LANE_HALF_WIDTH_M
DETECT_LEFT_M = 1.75 + 1.5     # mapeye 는 close 3.0 m 로 틈을 메운다. 래스터 띠라 왼쪽 여유 1.5 m 로 대신한다
DETECT_RIGHT_M = 1.75 + 3.5    # 차로 반폭 + 갓길 (mapeye 와 같음)
DETECT_BUFFER_M = 2.0          # 도로 바깥으로 더 넓히는 여유 (양쪽). 그 뒤 화면에서 볼록 껍질 하나로 묶는다
# detection_area 를 칠하는 본선 linkType. mapeye A2LinkRoiBuilder.java:349-355 와 같은 허용 목록이다.
# 7~12(휴게소·졸음쉼터)와 결측·파싱 실패·목록 밖 코드(100, 300 등)는 칠하지 않는다.
# 단 화면에 목록 링크가 하나도 안 그려지면(다른 코드 체계 구간: linkType 100~104, 300) 7~12 만 빼고 칠한다.
MAINLINE_LINK_TYPES = {str(i) for i in (1, 2, 3, 4, 5, 6, 13, 14, 99)}
REST_LINK_TYPES = {str(i) for i in range(7, 13)}
MIN_LINE_PX = 5.0  # CVAT polyline 으로 내는 최소 길이 (px)
INTERSECTION_LINK_TYPE = "1"
SIGNAL_BACK_M = 50.0           # mapeye SignalWaitRoiGenerator.MAX_BACK_M
CHAIN_MAX_HOPS, CHAIN_MAX_M = 2, 120.0  # mapeye MergeDivergeLaneService
MERGE_NODE_TYPE = 7

KEEP_TYPES = ("A2_LINK", "B2_SURFACELINEMARK", "B3_SURFACEMARK")
TUNNEL_ROAD_TYPE = "2"  # A2_LINK roadType: 터널

PRESET_COLS = (
    "id", "cctvId", "presetId", "imageWidth", "imageHeight", "status", "enabled", "homographyMatrix",
    "cameraRotationPitch", "cameraRotationYaw", "cameraRotationRoll", "cameraFov",
    "calibX", "calibY", "calibZ", "referenceFrame",
)
MANIFEST_COLS = (
    "region", "cctvId", "presetId", "stem", "split", "ok", "reason", "cam_dist_m", "fov",
    "cam_height_m", "h_err_px", "road_frac", "lane_px", "n_feats", "road_iou",
)


# ── 입력 로드 ─────────────────────────────────────────────────────────────
def as_int(v):
    """"3", 3, "3.0" → 3. 비었거나 숫자가 아니면 None."""
    try:
        return int(float(v))
    except (TypeError, ValueError, OverflowError):
        return None


def code_str(v):
    """코드값을 문자열로 맞춘다: 6, "6", "6.0" → "6". 정수와 같은 값이 아니면("1.5", "abc") 그대로(없으면 "")."""
    try:
        n = float(v)
    except (TypeError, ValueError):
        return str(v or "")
    return str(int(n)) if n.is_integer() else str(v)


def load_hdmap(dump, cache):
    """HDMAP_INFO 덤프에서 A2/B2/B3(횡단보도) 피처와 합류/분기 노드(A1 nodeType 7) id 를 읽고,
    전체 그래프에서 merge/diverge 링크(md)를 정한다.

    결과는 cache 에 pickle 로 저장한다.
    """
    if cache.exists() and cache.stat().st_mtime >= dump.stat().st_mtime:
        with cache.open("rb") as f:
            return pickle.load(f)
    feats, skipped, merge_nodes = [], Counter(), set()
    with gzip.open(dump, "rt", encoding="utf-8", errors="replace") as f:
        for row in iter_rows(f, "HDMAP_INFO"):
            if not (isinstance(row, list) and len(row) == 13):
                sys.exit(f"{dump}: HDMAP_INFO 덤프 형식이 예상과 다릅니다 (컬럼 목록 없는 INSERT, 13컬럼이어야 함)")
            typ = row[10]
            if typ == "A1_NODE":
                attr = json.loads(row[11])
                if as_int(attr.get("nodeType")) == MERGE_NODE_TYPE:
                    merge_nodes.add(str(attr.get("id", row[0])))
                continue
            if typ not in KEEP_TYPES:
                continue
            attr = json.loads(row[11])
            kind = str(attr.get("kind", ""))
            if typ == "B3_SURFACEMARK" and kind != CROSSWALK_KIND:
                continue
            try:
                parts = attach_z(parse_mysql_geom(row[3]), json.loads(row[4]))
            except (ValueError, struct.error):
                skipped["bad_geometry"] += 1
                continue
            if not parts:
                skipped["no_z"] += 1
                continue
            feats.append({
                "type": typ, "kind": kind, "id": str(attr.get("id", row[0])),
                "l": attr.get("l_LinkId", ""), "r": attr.get("r_LinkId", ""), "parts": parts,
                "road_type": str(attr.get("roadType", "")),
                "nodes": (attr.get("fromNodeId", ""), attr.get("toNodeId", "")),
                "lane_no": as_int(attr.get("laneNo")),
                "link_type": code_str(attr.get("linkType")),
            })
    if not feats:
        sys.exit(f"{dump}: 남은 HD맵 피처가 0개입니다 (건너뜀: {dict(skipped)})")
    bbox = np.array([
        [min(p[:, 0].min() for p in ft["parts"]), min(p[:, 1].min() for p in ft["parts"]),
         max(p[:, 0].max() for p in ft["parts"]), max(p[:, 1].max() for p in ft["parts"])]
        for ft in feats
    ])
    md = merge_diverge_links([ft for ft in feats if ft["type"] == "A2_LINK"], merge_nodes)
    hd = {"feats": feats, "bbox": bbox, "merge_nodes": merge_nodes, "md": md}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as f:
        pickle.dump(hd, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"HD맵 피처 {len(feats):,}개, 합류/분기 노드 {len(merge_nodes):,}개 "
          f"(merge 링크 {len(md[MERGE]):,}, diverge 링크 {len(md[DIVERGE]):,}) 로드 "
          f"(건너뜀: {dict(skipped)}) → 캐시 {cache}")
    return hd


def load_cameras(tgz):
    """본부 tgz 에서 CCTV 위치와 preset 행을 읽는다. 지정한 컬럼만 메모리에 담는다."""
    region = re.sub(r"^mapeye-db-|-\d{8}_\d{4}$", "", tgz.name.removesuffix(".tgz"))
    with tarfile.open(tgz) as tar:
        def table(name, keep):
            member = next(m for m in tar.getmembers() if m.name.endswith(f"/{name}.sql.gz"))
            text = gzip.decompress(tar.extractfile(member).read()).decode("utf-8", "replace")
            return list(iter_rows(text.split("\n"), name, keep))

        meta = {r["cctvId"]: (r["utmX"], r["utmY"]) for r in table("CCTV_META", ("cctvId", "utmX", "utmY"))}
        presets = table("CALIB_PRESET", PRESET_COLS)
    return region, meta, presets


# ── 마스크 생성 ───────────────────────────────────────────────────────────
def own_carriageway(links, cam_x, cam_y):
    """터널이면 카메라가 있는 굴의 링크 id 집합, 아니면 None (거르지 않음).

    가장 가까운 링크에서 출발해 좌우 인접(l/r) 또는 노드를 공유하는 링크를 따라간다.
    옆 굴은 노드도 좌우 인접도 공유하지 않으므로 빠진다.
    """
    if not links:
        return None

    def dist(ft):
        return min(float(np.hypot(q[:, 0] - cam_x, q[:, 1] - cam_y).min()) for q in map(densify, ft["parts"]))

    start = min(links, key=dist)
    if start.get("road_type") != TUNNEL_ROAD_TYPE:
        return None
    by_id = {ft["id"]: ft for ft in links}
    by_node = defaultdict(list)
    for ft in links:
        for node in ft.get("nodes", ()):
            if node:
                by_node[node].append(ft["id"])
    own, todo = {start["id"]}, [start["id"]]
    while todo:
        ft = by_id[todo.pop()]
        neighbors = [ft["l"], ft["r"], *(i for node in ft.get("nodes", ()) if node for i in by_node[node])]
        for i in neighbors:
            if i in by_id and i not in own:
                own.add(i)
                todo.append(i)
    return own


def road_half_width(link, lines_by_link):
    """차로 중심선에서 붙어 있는 차선까지의 거리(중앙값). 차선을 못 찾으면 1.8m."""
    boundary = lines_by_link.get(link["id"])
    if not boundary:
        return DEFAULT_HALF_LANE_M
    b = np.concatenate(boundary)[:, :2]
    a = np.concatenate([densify(p) for p in link["parts"]])[:, :2]
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)).min(axis=1)
    return float(np.clip(np.median(d), 1.2, 3.0))


def line_len(xyz):
    return float(np.hypot(*np.diff(xyz[:, :2], axis=0).T).sum())


def parts_len(parts):
    """파트 길이의 합. 파트 사이 간격은 넣지 않는다."""
    return sum(line_len(p) for p in parts)


def tail_parts(parts, m):
    """파트 목록의 끝에서 파트 길이로만 m(m) 만큼 남긴다. 파트 경계는 그대로 둔다."""
    out = []
    for p in parts[::-1]:
        length = line_len(p)
        if length >= m:
            out.append(tail(p, m))
            break
        out.append(p)
        m -= length
    return out[::-1]


def flip(parts):
    """파트 목록을 진행 방향 반대로: 파트 순서와 각 파트의 점 순서를 뒤집는다."""
    return [p[::-1] for p in parts[::-1]]


def tail(xyz, m):
    """선의 끝에서 m(m) 만큼만 남긴다."""
    rev = xyz[::-1]
    seg = np.hypot(*np.diff(rev[:, :2], axis=0).T)
    back = np.concatenate([[0.0], np.cumsum(seg)])  # 끝에서 각 꼭짓점까지 거리
    i = int(np.searchsorted(back, m))
    if i >= len(rev):
        return xyz
    if i == 0:
        return xyz[-1:]
    start = rev[i - 1] + (rev[i] - rev[i - 1]) * ((m - back[i - 1]) / seg[i - 1])
    return np.vstack([start, rev[:i][::-1]])


def road_class(ft, cam, max_range, near=1.0):
    """링크의 semantic 클래스. 방향은 보이는 구간(카메라 앞 near 이상, max_range 안)의 첫 점과 끝 점 깊이로 정한다."""
    lane = ft.get("lane_no")
    if lane is None or not 1 <= lane < MAX_LANE_NO:
        return ROAD_UNKNOWN
    pts = densify(np.concatenate(ft["parts"]))  # 파트를 이어 붙인 중심선. 꼭짓점 순서 = 주행 방향
    depth = -cam.to_cam(pts)[:, 2]
    d = depth[(depth >= near) & (np.hypot(pts[:, 0] - cam.x, pts[:, 1] - cam.y) <= max_range)]
    if len(d) < 2 or d[-1] == d[0]:
        return ROAD_UNKNOWN
    return (APPROACH if d[-1] < d[0] else RECEDE)[min(lane, 3) - 1]


def signal_wait_lines(links):
    """교차로(linkType 1) 링크의 fromNode 에서 비교차로 앞 링크를 거슬러 누적 50 m 구간 (mapeye collectApproachChain).

    반환: 칠할 (n,3) 선 목록. 여러 파트 링크는 파트별로 낸다 (간격은 칠하지도, 길이에 넣지도 않는다).
    """
    by_to = defaultdict(list)
    for ft in links:
        if ft.get("nodes", ("", ""))[1]:
            by_to[ft["nodes"][1]].append(ft)
    out, starts = [], set()
    for x in links:
        node = x.get("nodes", ("", ""))[0]
        if x.get("link_type") != INTERSECTION_LINK_TYPE or not node or node in starts:
            continue
        starts.add(node)  # 같은 노드에서 시작하면 체인도 같다
        acc, visited = 0.0, set()
        while acc < SIGNAL_BACK_M and node:
            # ponytail: 갈림길은 첫 후보만 따라간다 (mapeye 와 같음)
            pred = next((c for c in by_to.get(node, ())
                         if c.get("link_type") != INTERSECTION_LINK_TYPE and c["id"] not in visited), None)
            if pred is None:
                break
            visited.add(pred["id"])
            length, rest = parts_len(pred["parts"]), SIGNAL_BACK_M - acc
            out.extend(tail_parts(pred["parts"], rest))
            acc += min(length, rest)
            node = pred["nodes"][0]
    return out


def _end_vec(ft, outgoing):
    """노드 접속 방향 단위 벡터: outgoing 이면 첫 파트의 처음 두 점, 아니면 마지막 파트의 마지막 두 점."""
    line = ft["parts"][0] if outgoing else ft["parts"][-1]
    if len(line) < 2:
        return None
    a, b = (line[0], line[1]) if outgoing else (line[-2], line[-1])
    v = b[:2] - a[:2]
    n = float(np.hypot(*v))
    return v / n if n > 0 else None


def _rightmost(cands, ref, outgoing):
    """cross(진입, 진출) 이 가장 작은 후보 = 가장 오른쪽 (mapeye rightmostByCross)."""
    best, best_cross = None, np.inf
    for c in cands:
        v = _end_vec(c, outgoing)
        if v is None:
            continue
        a, b = (ref, v) if outgoing else (v, ref)
        # mapeye GeoMath.cross 와 달리 단위벡터끼리 외적한다: 꼭짓점 간격(끝 선분 길이)이 판정을 바꾸지 않게
        cross = a[0] * b[1] - a[1] * b[0]
        if cross < best_cross:
            best, best_cross = c, cross
    return best


def merge_diverge_links(links, merge_nodes):
    """합류/분기 노드(nodeType 7)의 가장 오른쪽 링크 + 체인 (mapeye MergeDivergeLaneService).

    HD맵 전체 링크로 한 번 부른다 (load_hdmap). 반환 {MERGE: [(링크 id, [(n,3) 파트, ...])], DIVERGE: [...]}.
    파트는 따로 둔다: 길이는 파트 길이만 더하고(간격 제외), 칠할 때도 파트별로 그린다.
    합계 120 m 상한은 첫 링크에도 적용한다 (mapeye 는 첫 링크를 길이 검사 없이 넣는다):
    첫 링크가 길면 노드 쪽 120 m 만 남긴다 (merge = 노드로 들어오는 끝 쪽, diverge = 노드에서 나가는 시작 쪽).
    """
    def valid(ft):
        return ft.get("lane_no") is not None and ft["lane_no"] < MAX_LANE_NO

    inc, out = defaultdict(list), defaultdict(list)
    for ft in links:
        frm, to = ft.get("nodes", ("", ""))
        if to:
            inc[to].append(ft)
        if frm:
            out[frm].append(ft)
    result = {MERGE: [], DIVERGE: []}
    for node in sorted(set(merge_nodes) & (inc.keys() | out.keys())):
        for bit, outgoing in ((MERGE, False), (DIVERGE, True)):
            side, other = (out, inc) if outgoing else (inc, out)
            cands = [c for c in side.get(node, ()) if valid(c)] if len(side.get(node, ())) >= 2 else []
            refs = other.get(node, ())
            ref = _end_vec(refs[0], not outgoing) if len(cands) >= 2 and refs else None
            cur = _rightmost(cands, ref, outgoing) if ref is not None else None
            if cur is None:
                continue
            # tail 이 노드 쪽을 남기도록 분기는 뒤집어 자르고 되돌린다
            first = tail_parts(flip(cur["parts"]) if outgoing else cur["parts"], CHAIN_MAX_M)
            result[bit].append((cur["id"], flip(first) if outgoing else first))
            total = min(parts_len(cur["parts"]), CHAIN_MAX_M)
            for _ in range(CHAIN_MAX_HOPS):  # 합류는 이전 링크, 분기는 다음 링크
                nxt = [c for c in side.get(cur["nodes"][1] if outgoing else cur["nodes"][0], ()) if valid(c)]
                if len(nxt) == 1:
                    cur = nxt[0]
                else:
                    r = _end_vec(cur, not outgoing) if nxt else None
                    cur = _rightmost(nxt, r, outgoing) if r is not None else None
                if cur is None or total + parts_len(cur["parts"]) > CHAIN_MAX_M:
                    break
                result[bit].append((cur["id"], list(cur["parts"])))
                total += parts_len(cur["parts"])
    return result


def render(cam, hd, w, h, max_range, lines_out=None, lanes_out=None):
    """카메라 주변 HD맵을 (h,w) semantic 마스크와 zone 비트마스크로 그린다.

    lines_out 에 리스트를 주면 lane_marking/stop_line 의 화면 좌표 구간을 (클래스 id, (n,2)) 로 덧붙인다 (CVAT polyline 용).
    lanes_out 에 리스트를 주면 차로 번호 래스터 (h,w) uint8 을 덧붙인다 (CVAT 에서 같은 클래스의 차로를 따로 내는 데 쓴다).
    마스크에 실제로 칠한 조각(draw_strip 의 keep)만, 최종 마스크에서 자기 클래스 자리(drawn_runs) 밖 구간과
    MIN_LINE_PX 보다 짧은 구간은 빼고 낸다.

    반환: (semantic 마스크, zone 비트마스크, max_range 안의 링크 점 (n,3), 선택된 피처 수)
    """
    r = max_range + 100
    bb = hd["bbox"]
    sel = np.flatnonzero(
        (bb[:, 2] >= cam.x - r) & (bb[:, 0] <= cam.x + r) & (bb[:, 3] >= cam.y - r) & (bb[:, 1] <= cam.y + r)
    )
    feats = [hd["feats"][i] for i in sel]
    links = [ft for ft in feats if ft["type"] == "A2_LINK"]
    lines = [ft for ft in feats if ft["type"] == "B2_SURFACELINEMARK"]
    marks = [ft for ft in feats if ft["type"] == "B3_SURFACEMARK"]
    own = own_carriageway(links, cam.x, cam.y)
    if own is not None:  # 터널: 옆 굴의 지도가 벽에 그려지지 않게 한다
        links = [ft for ft in links if ft["id"] in own]
        lines = [ft for ft in lines if ft["l"] in own or ft["r"] in own]

    lines_by_link = defaultdict(list)
    for ft in lines:
        for key in (ft["l"], ft["r"]):
            if key:
                lines_by_link[key].extend(densify(p) for p in ft["parts"])

    mask, lane_no = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8)
    if lanes_out is not None:
        lanes_out.append(lane_no)
    for ft in links:  # 방향 × 차로 띠
        half, cls = road_half_width(ft, lines_by_link), road_class(ft, cam, max_range)
        for part in ft["parts"]:
            draw_strip(mask, cam, part, half, cls, max_range, min_px=0)
            draw_strip(lane_no, cam, part, half, ft.get("lane_no") or 0, max_range, min_px=0)
    for ft in marks:  # crosswalk
        for part in ft["parts"]:
            draw_polygon(mask, cam, part, CROSSWALK, max_range)
    drawn = []  # (클래스, 중심선 화면 좌표, 칠한 조각)
    for cls in (LANE_MARKING, STOP_LINE):  # 뒤에 그린 것이 덮는다 (CVAT z_order 도 같은 순서)
        for ft in lines:
            if B2_KIND_CLASS.get(ft["kind"]) == cls:
                for part in ft["parts"]:
                    pts, keep = draw_strip(mask, cam, part, B2_WIDTH_M[cls] / 2, cls, max_range)
                    if lines_out is not None and keep.any():
                        drawn.append((cls, cam.to_px(cam.to_cam(pts), w, h), keep))

    link_pts = np.concatenate([densify(p) for ft in links for p in ft["parts"]]) if links else np.zeros((0, 3))
    link_pts = link_pts[np.hypot(link_pts[:, 0] - cam.x, link_pts[:, 1] - cam.y) <= max_range]
    if len(link_pts):
        far_ignore(mask, cam, float(np.median(link_pts[:, 2])), max_range)
    for cls, uv, keep in drawn:  # far_ignore 뒤라야 IGNORE 구간을 뺄 수 있다
        # 자기 클래스로 칠한 자리(3×3 팽창까지 허용, 다른 선 클래스·IGNORE 는 제외)만 낸다: 차선은 정지선이 덮은 자리에서 끊긴다
        # (가져올 때 정지선 폭이 원본보다 좁아도 차선이 그 자리에 드러나지 않게)
        lines_out.extend((cls, run) for run in drawn_runs(uv, keep, mask, (cls,)) if line_len(run) >= MIN_LINE_PX)

    zones = np.zeros((h, w), np.uint8)

    def paint(bit, lines, left, right=None, convex=None):
        """띠를 칠한다. convex="whole" 이면 전체를 볼록 껍질 하나로, "each" 면 떨어진 덩어리마다 하나씩 채운다."""
        layer = np.zeros((h, w), np.uint8)
        for line in lines:
            draw_strip(layer, cam, line, left, 1, max_range, min_px=0, right_w=right)
        blobs = cv2.findContours(layer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if convex else ()
        for pts in [np.concatenate(blobs)] if convex == "whole" and blobs else blobs:
            cv2.fillConvexPoly(layer, cv2.convexHull(pts), 1)
        zones[layer > 0] |= bit
        return layer.any()

    main = [p for ft in links if ft.get("link_type") in MAINLINE_LINK_TYPES for p in ft["parts"]]
    det_l, det_r = DETECT_LEFT_M + DETECT_BUFFER_M, DETECT_RIGHT_M + DETECT_BUFFER_M
    # detection_area 는 볼록한 영역 하나: 방향이 갈린 도로·곡선 안쪽·중앙분리대도 함께 덮인다
    if not paint(DETECTION_AREA, main, det_l, det_r, convex="whole"):  # 화면에 목록 링크 없음 → 이전 규칙
        other = [p for ft in links if ft.get("link_type") not in REST_LINK_TYPES for p in ft["parts"]]
        paint(DETECTION_AREA, other, det_l, det_r, convex="whole")
    paint(SIGNAL_WAIT, signal_wait_lines(links), LANE_HALF_M, convex="each")
    visible = {ft["id"] for ft in links}  # 검색 상자와 자기 굴 필터를 통과한 링크
    for bit in (MERGE, DIVERGE):
        paint(bit, [p for fid, parts in hd.get("md", {}).get(bit, ()) if fid in visible for p in parts], LANE_HALF_M)
    return mask, zones, link_pts, len(feats)


# ── 필터와 저장 ───────────────────────────────────────────────────────────
def split_of(cctv_id):
    """cctvId 해시로 split 을 정한다 (약 80/10/10). 같은 카메라는 항상 같은 split."""
    bucket = int(hashlib.md5(cctv_id.encode()).hexdigest(), 16) % 10
    return "val" if bucket == 0 else "test" if bucket == 1 else "train"


def road_iou(mask, pred_path):
    """투영 road(1~10)와 예측 road(0 이 아닌 픽셀)의 IoU. 예측 파일이 없으면 nan."""
    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
    if pred is None:
        return float("nan")
    pred = cv2.resize(pred, mask.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    valid = mask != IGNORE
    gt = (mask > 0) & valid
    pred &= valid
    union = (gt | pred).sum()
    return float((gt & pred).sum() / union) if union else float("nan")


def build_one(p, meta_xy, hd, a, lines_out=None, lanes_out=None):
    """preset 한 행을 처리한다. 반환: (manifest 행, 프레임 원본 바이트, 영상, semantic 마스크, zone 마스크).

    lines_out, lanes_out: render 에 넘긴다 (CVAT polyline 용 선의 화면 좌표, 차로 번호 래스터).
    """
    stem = re.sub(r"[^A-Za-z0-9._()-]", "_", f"{p['cctvId']}__{p['presetId'] or p['id']}")
    rec = dict.fromkeys(MANIFEST_COLS, "")
    rec.update(cctvId=p["cctvId"], presetId=p["presetId"], stem=stem, split=split_of(p["cctvId"]), ok=0)

    need = ("cameraFov", "cameraRotationPitch", "cameraRotationYaw", "calibX", "calibY", "calibZ", "referenceFrame")
    if p["enabled"] != 1 or p["status"] != "CALIBRATED" or any(p[k] is None for k in need):
        rec["reason"] = "not_calibrated"
        return rec, None, None, None, None
    rec["fov"] = p["cameraFov"]
    raw = base64.b64decode(p["referenceFrame"].split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        rec["reason"] = "bad_frame"
        return rec, None, None, None, None

    reasons = []
    if not 2.0 <= p["cameraFov"] <= 120.0:
        rec["reason"] = "bad_fov"
        return rec, raw, img, None, None
    # CCTV_META 위치와 calibX/Y 의 거리는 참고용으로만 남긴다. 탈락 사유가 아니다 (calibX/Y 가 맞는 값)
    if meta_xy is not None and None not in meta_xy:
        rec["cam_dist_m"] = round(float(np.hypot(p["calibX"] - meta_xy[0], p["calibY"] - meta_xy[1])), 1)

    h, w = img.shape[:2]
    cam = Camera(
        fov=p["cameraFov"], pitch=p["cameraRotationPitch"], yaw=p["cameraRotationYaw"],
        roll=p["cameraRotationRoll"] or 0, x=p["calibX"], y=p["calibY"], z=p["calibZ"],
        w=p["imageWidth"] or w, h=p["imageHeight"] or h,
    )
    mask, zones, link_pts, n_feats = render(cam, hd, w, h, a.max_range, lines_out, lanes_out)
    rec["n_feats"] = n_feats
    rec["road_frac"] = round(float(np.isin(mask, ROAD_CLASSES).mean()), 4)
    rec["lane_px"] = int((mask == LANE_MARKING).sum())
    if len(link_pts):
        rec["cam_height_m"] = round(float(cam.z - np.median(link_pts[:, 2])), 2)
    if rec["road_frac"] < a.min_road_frac:
        reasons.append("no_road")
    if rec["lane_px"] == 0:
        reasons.append("no_lane")

    err = h_error_px(cam, p["homographyMatrix"], link_pts)
    if not np.isnan(err):
        rec["h_err_px"] = round(err, 2)  # 참고용. 탈락 사유가 아니다 (CVAT 에서 사람이 판단)

    if a.road_pred_dir is not None:
        iou = road_iou(mask, a.road_pred_dir / f"{stem}.png")
        if not np.isnan(iou):
            rec["road_iou"] = round(iou, 3)
            if iou < a.min_road_iou:
                reasons.append("low_road_iou")

    rec["reason"] = ",".join(reasons)
    rec["ok"] = int(not reasons)
    return rec, raw, img, mask, zones


_PALETTE = np.zeros((256, 3), np.uint8)  # BGR
_PALETTE[ROAD_UNKNOWN] = (128, 128, 128)
_PALETTE[list(APPROACH)] = [(80, 160, 0), (60, 200, 60), (120, 230, 120)]   # 초록 계열
_PALETTE[list(RECEDE)] = [(160, 80, 0), (200, 120, 40), (230, 170, 100)]    # 파랑 계열
_PALETTE[LANE_MARKING] = (255, 255, 255)
_PALETTE[STOP_LINE] = (0, 0, 255)
_PALETTE[CROSSWALK] = (255, 0, 255)
_PALETTE[IGNORE] = (80, 0, 0)
ZONE_BGR = {DETECTION_AREA: (0, 255, 255), SIGNAL_WAIT: (0, 0, 255), MERGE: (255, 128, 0), DIVERGE: (0, 128, 255)}


def _hex(bgr):
    return "#{:02x}{:02x}{:02x}".format(*map(int, bgr[::-1]))


def classes_info():
    """classes.json 내용: semantic id/이름/색, zone 비트/이름/색 (색은 #rrggbb)."""
    return {
        "semantic": [{"id": i, "name": n, "color": _hex(_PALETTE[i])} for i, n in SEMANTIC_NAMES.items()],
        "zones": [{"bit": b, "name": n, "color": _hex(ZONE_BGR[b])} for b, n in ZONE_NAMES.items()],
    }


def overlay(img, mask, zones=None):
    """검수용: semantic 마스크를 영상 위에 반투명으로 얹고, zone 윤곽선을 덧그린다."""
    blend = (0.5 * img + 0.5 * _PALETTE[mask]).astype(np.uint8)
    out = np.where((mask > 0)[..., None], blend, img)
    if zones is not None:
        for bit, color in ZONE_BGR.items():
            contours, _ = cv2.findContours(((zones & bit) > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 2)
    return out


OUT_ITEMS = ("train", "val", "test", "rejected", "overlays", "manifest.csv", "classes.json", "cvat",
             "cvat_imported.txt", "cvat_moved.csv")


def prepare_out(out, overwrite):
    """이전 산출물이 있으면 --overwrite 일 때만 지운다. 이 스크립트가 만든 항목만 지운다."""
    existing = [out / name for name in OUT_ITEMS if (out / name).exists()]
    if existing and not overwrite:
        sys.exit(f"{out} 에 이전 산출물이 있습니다. 덮어쓰려면 --overwrite 를 주세요.")
    for path in existing:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    out.mkdir(parents=True, exist_ok=True)


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def save_one(out, rec, region, raw, img, mask, zones, lines, info, cvat, lane_no=None):
    """preset 한 장의 산출물을 쓴다. 통과분은 <split>/ 와 cvat/<region>/, 투영은 됐지만 탈락한 것은
    rejected/ 와 cvat/<region>_fail/ (CVAT 에서 include 태그를 붙여야 학습셋에 들어간다). mask 가 없으면 안 쓴다.
    cvat: 패키지 이름 → (images.zip, [(name, w, h, shapes)]). 다 쓴 뒤 write_cvat 으로 닫는다."""
    if mask is None:
        return
    verdict = "pass" if rec["ok"] else "fail"
    jpg = cv2.imencode(".jpg", overlay(img, mask, zones))[1].tobytes()
    write_bytes(out / "overlays" / verdict / f"{rec['stem']}.jpg", jpg)
    base, pkg = (out / rec["split"], region) if rec["ok"] else (out / hdmap_cvat.REJECTED, f"{region}_fail")
    frame = raw if raw[:2] == b"\xff\xd8" else cv2.imencode(".jpg", img)[1].tobytes()
    write_bytes(base / "images" / f"{rec['stem']}.jpg", frame)
    write_bytes(base / "masks" / f"{rec['stem']}.png", cv2.imencode(".png", mask)[1].tobytes())
    write_bytes(base / "zones" / f"{rec['stem']}.png", cv2.imencode(".png", zones)[1].tobytes())
    if pkg not in cvat:
        (out / "cvat" / pkg).mkdir(parents=True, exist_ok=True)
        cvat[pkg] = (zipfile.ZipFile(out / "cvat" / pkg / "images.zip", "w"), [])
    name = f"{rec['stem']}.jpg"
    cvat[pkg][0].writestr(name, frame)  # jpg 는 이미 압축돼 있어 ZIP_STORED
    cvat[pkg][1].append((name, mask.shape[1], mask.shape[0], hdmap_cvat.mask_shapes(mask, zones, lines, info, lane_no)))


def write_cvat(out, cvat):
    for pkg, (zf, items) in cvat.items():
        zf.close()
        hdmap_cvat.write_xml(out / "cvat" / pkg / "annotations.xml", items)
        print(f"CVAT {pkg}: {len(items)}장, 도형 {sum(len(it[3]) for it in items):,}개")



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
    try:
        list(iter_rows(["INSERT INTO `U` VALUES (1,'a');"], "U", keep=("a",)))
        raise AssertionError("컬럼 목록 없는 INSERT 에 keep → ValueError 여야 함")
    except ValueError:
        pass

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

    # 6) render: 차로 2개(링크 2개) + 가운데 차선 + 왼쪽 중앙선 + 정지선 + 횡단보도
    def feat(typ, kind, fid, pts, left="", right=""):
        return {"type": typ, "kind": kind, "id": fid, "l": left, "r": right, "parts": [np.array(pts, float)]}

    feats = [
        {**feat("A2_LINK", "", "L1", [[998.2, 2010, 0], [998.2, 2200, 0]]), "link_type": "6"},
        {**feat("A2_LINK", "", "L2", [[1001.8, 2010, 0], [1001.8, 2200, 0]]), "link_type": "6"},
        feat("B2_SURFACELINEMARK", "503", "b1", [[1000, 2010, 0], [1000, 2200, 0]], "L1", "L2"),
        feat("B2_SURFACELINEMARK", "501", "b2", [[996.4, 2010, 0], [996.4, 2200, 0]], "", "L1"),
        feat("B2_SURFACELINEMARK", "505", "b3", [[1003.6, 2010, 0], [1003.6, 2200, 0]], "L2", ""),
        feat("B2_SURFACELINEMARK", "530", "b4", [[996.4, 2030, 0], [1003.6, 2030, 0]]),
        feat("B3_SURFACEMARK", "5321", "c1", [[996.4, 2040, 0], [1003.6, 2040, 0], [1003.6, 2044, 0], [996.4, 2044, 0]]),
        feat("A2_LINK", "", "FAR", [[5000, 5000, 0], [5000, 5100, 0]]),
    ]
    def mkhd(fs, merge_nodes=()):
        bbox = np.array([[*f["parts"][0][:, :2].min(0), *f["parts"][0][:, :2].max(0)] for f in fs])
        md = merge_diverge_links([f for f in fs if f["type"] == "A2_LINK"], merge_nodes)
        return {"feats": fs, "bbox": bbox, "merge_nodes": set(merge_nodes), "md": md}

    def at(x, y):
        u, v = cam.to_px(cam.to_cam(np.array([[x, y, 0.0]])), 720, 480)[0]
        return int(round(v)), int(round(u))

    hd = mkhd(feats)
    mask, zones, link_pts, n = render(cam, hd, 720, 480, 100)
    assert n == 7  # FAR 는 선택되지 않음
    # laneNo 없는 링크 = road_unknown, 501 은 lane_marking 으로 합쳐진다
    assert set(np.unique(mask).tolist()) == {0, ROAD_UNKNOWN, LANE_MARKING, STOP_LINE, CROSSWALK, IGNORE}
    assert len(link_pts) and np.hypot(link_pts[:, 0] - cam.x, link_pts[:, 1] - cam.y).max() <= 100
    assert mask[470, 360] == LANE_MARKING and mask[470, 330] == ROAD_UNKNOWN  # 화면 아래 중앙 = 차선, 그 옆 = 도로
    assert mask[at(996.4, 2060)] == LANE_MARKING  # B2 501(중앙선) → lane_marking
    assert zones.dtype == np.uint8 and zones.max() <= 15 and (zones & DETECTION_AREA)[470, 360]
    # lines_out: lane_marking/stop_line 의 화면 좌표 연속 구간 (CVAT polyline 원천)
    lines = []
    assert (render(cam, hd, 720, 480, 100, lines_out=lines)[0] == mask).all()
    assert {c for c, _ in lines} == {LANE_MARKING, STOP_LINE}
    # 규칙 변경: 2 → 4. 503, 501 (505 는 클래스 없음) 둘 다 정지선(y=2030)과 만나 그 앞뒤로 나뉜다
    assert sum(c == LANE_MARKING for c, _ in lines) == 4
    assert all(len(uv) >= 2 and np.isfinite(uv).all() for _, uv in lines)
    stop = next(uv for c, uv in lines if c == STOP_LINE)
    assert np.allclose(stop[0], at(996.4, 2030)[::-1], atol=1) and np.allclose(stop[-1], at(1003.6, 2030)[::-1], atol=1)

    # 7) split 은 cctvId 만으로 정해진다
    assert split_of("C-0010-0539E") == split_of("C-0010-0539E")
    assert {split_of(str(i)) for i in range(200)} == {"train", "val", "test"}

    # 8) build_one: 필터 사유
    a = argparse.Namespace(max_range=100.0, min_road_frac=0.03,
                           min_road_iou=0.5, road_pred_dir=None)
    ok, buf = cv2.imencode(".jpg", np.full((480, 720, 3), 90, np.uint8))
    frame = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    preset = {"id": 1, "cctvId": "CAM", "presetId": "p1", "enabled": 1, "status": "CALIBRATED",
              "imageWidth": 720, "imageHeight": 480, "homographyMatrix": None, "cameraFov": 30,
              "cameraRotationPitch": -10, "cameraRotationYaw": 0, "cameraRotationRoll": 0,
              "calibX": 1000, "calibY": 2000, "calibZ": 10, "referenceFrame": frame}
    rec, raw, img, m, z = build_one(preset, (1000, 2000), hd, a)
    assert rec["ok"] == 1 and rec["reason"] == "" and m.shape == (480, 720) and raw[:2] == b"\xff\xd8", rec
    assert z.shape == m.shape and z.max() <= 15 and set(np.unique(m).tolist()) <= {*range(11), IGNORE}
    assert rec["lane_px"] == int((m == LANE_MARKING).sum()) > 0
    assert overlay(img, m, z).shape == img.shape
    assert abs(rec["cam_height_m"] - 10) < 1e-6
    assert build_one({**preset, "enabled": 0}, (1000, 2000), hd, a)[0]["reason"] == "not_calibrated"
    assert build_one({**preset, "cameraFov": 1.0}, (1000, 2000), hd, a)[0]["reason"] == "bad_fov"
    # 메타 위치가 없거나 calibX/Y 와 멀어도 탈락이 아니다. 거리는 cam_dist_m 에 참고용으로 남는다
    nometa = build_one(preset, None, hd, a)[0]
    assert nometa["ok"] == 1 and nometa["reason"] == "" and nometa["cam_dist_m"] == "", nometa
    distant = build_one(preset, (1000, 2500), hd, a)[0]
    assert distant["ok"] == 1 and distant["reason"] == "" and distant["cam_dist_m"] == 500.0, distant
    far = build_one({**preset, "calibX": 9000, "calibY": 9000}, (9000, 9000), hd, a)[0]
    assert far["ok"] == 0 and "no_road" in far["reason"]

    # 9) 터널: 카메라가 있는 굴(가장 가까운 링크와 이어진 링크)만 남긴다
    def tlink(fid, pts, left="", right="", nodes=("", ""), road_type="2"):
        return {**feat("A2_LINK", "", fid, pts, left, right), "road_type": road_type, "nodes": nodes, "link_type": "6"}

    own_a = tlink("T1", [[998.2, 2010, 0], [998.2, 2100, 0]], right="T2", nodes=("n1", "n2"))
    own_b = tlink("T2", [[1001.8, 2010, 0], [1001.8, 2100, 0]], left="T1", nodes=("n3", "n4"))
    own_c = tlink("T3", [[998.2, 2100, 0], [998.2, 2200, 0]], nodes=("n2", "n5"))  # T1 과 노드 n2 공유
    opp = tlink("OPP", [[1030, 2010, 0], [1030, 2200, 0]], nodes=("n8", "n9"))     # 옆 굴: 이어지지 않음
    tunnel_links = [own_a, own_b, own_c, opp]
    assert own_carriageway(tunnel_links, 1000, 2000) == {"T1", "T2", "T3"}
    assert own_carriageway([{**ft, "road_type": "1"} for ft in tunnel_links], 1000, 2000) is None  # 야외
    assert own_carriageway([], 1000, 2000) is None
    assert own_carriageway(links=[ft for ft in feats if ft["type"] == "A2_LINK"], cam_x=1000, cam_y=2000) is None  # 키 없는 옛 피처

    tfeats = tunnel_links + [
        feat("B2_SURFACELINEMARK", "503", "t1", [[1000, 2010, 0], [1000, 2200, 0]], "T1", "T2"),
        feat("B2_SURFACELINEMARK", "503", "t2", [[1028.2, 2010, 0], [1028.2, 2200, 0]], "OPP", ""),
        feat("B2_SURFACELINEMARK", "503", "t3", [[1002, 2010, 0], [1002, 2200, 0]]),  # 링크 참조 없음
    ]
    thd = {"feats": tfeats, "bbox": np.array([[*f["parts"][0][:, :2].min(0), *f["parts"][0][:, :2].max(0)] for f in tfeats])}
    with_filter, with_zones, _, _ = render(cam, thd, 720, 480, 300)
    for ft in tfeats:
        ft["road_type"] = "1"
    without_filter, without_zones, _, _ = render(cam, thd, 720, 480, 300)
    for cls in (ROAD_UNKNOWN, LANE_MARKING):
        assert (with_filter == cls).sum() < (without_filter == cls).sum(), cls  # 옆 굴과 참조 없는 선이 빠짐
    assert (with_filter == LANE_MARKING).sum() > 0 and with_filter[470, 360] == LANE_MARKING  # 자기 굴 차선은 남음
    # zone 에도 자기 굴 필터가 걸린다
    assert 0 < (with_zones & DETECTION_AREA).sum() < (without_zones & DETECTION_AREA).sum()
    assert not (with_zones & DETECTION_AREA)[at(1030, 2120)] and (without_zones & DETECTION_AREA)[at(1030, 2120)]

    # 10) 방향 × 차로: 꼭짓점 순서대로 카메라 깊이가 줄면 approach, 늘면 recede
    def link(fid, pts, lane_no=None, link_type="6", nodes=("", "")):
        return {**feat("A2_LINK", "", fid, pts), "lane_no": lane_no, "link_type": link_type, "nodes": nodes}

    toward = [[1001.8, 2200, 0], [1001.8, 2010, 0]]  # 북 → 남: 카메라로 다가옴
    away = [[998.2, 2010, 0], [998.2, 2200, 0]]      # 남 → 북: 멀어짐
    expect = {1: 0, 2: 1, 3: 2, 4: 2}  # laneNo → lane1 / lane2 / lane3plus / lane3plus
    for lane_no, k in expect.items():
        assert road_class(link("a", toward, lane_no), cam, 300) == APPROACH[k], lane_no
        assert road_class(link("r", away, lane_no), cam, 300) == RECEDE[k], lane_no
    for lane_no in (91, None):
        assert road_class(link("a", toward, lane_no), cam, 300) == ROAD_UNKNOWN, lane_no
    behind = [[1000, 1990, 0], [1000, 1900, 0]]
    assert road_class(link("b", behind, 1), cam, 300) == ROAD_UNKNOWN  # 보이는 점 < 2
    dmask, _, _, _ = render(cam, mkhd([link("A", toward, 1), link("R", away, 2)]), 720, 480, 300)
    assert dmask[at(1001.8, 2060)] == APPROACH[0] and dmask[at(998.2, 2060)] == RECEDE[1]

    # 11) detection_area: 진행방향 왼쪽 3.25 m, 오른쪽 5.25 m 에 여유 2 m 씩. linkType 7~12 는 빠진다
    det = render(cam, mkhd([link("M", [[1000, 2010, 0], [1000, 2200, 0]], 1),
                            link("REST", [[1030, 2010, 0], [1030, 2200, 0]], 1, link_type="8")]), 720, 480, 300)[1]
    bit = det & DETECTION_AREA
    assert bit[at(1000 - 5.0, 2060)] and not bit[at(1000 - 5.6, 2060)]  # 북행 링크의 왼쪽 = 서쪽
    assert bit[at(1000 + 7.0, 2060)] and not bit[at(1000 + 7.6, 2060)]
    assert not bit[at(1030, 2120)] and not bit[at(1030, 2150)]  # 휴게소 링크
    assert set(np.unique(det).tolist()) <= {0, DETECTION_AREA}
    # 11b) 떨어진 두 본선 → 볼록한 영역 하나 (사이도 덮는다)
    two = render(cam, mkhd([link("M", [[1000, 2010, 0], [1000, 2200, 0]], 1),
                            link("N", [[1030, 2010, 0], [1030, 2200, 0]], 1)]), 720, 480, 300)[1] & DETECTION_AREA
    assert two[at(1015, 2100)] and cv2.connectedComponents(two)[0] == 2
    hull = cv2.convexHull(cv2.findNonZero(two))
    assert abs(cv2.contourArea(hull) - int(two.sum())) < 0.02 * two.sum() + 50

    # 11c) CVAT: 같은 클래스(lane3plus)라도 차로 번호가 다르면 polygon 을 따로 낸다
    lanes_o = []
    fs34 = [link("L3", [[1000, 2010, 0], [1000, 2200, 0]], 3), link("L4", [[1003.5, 2010, 0], [1003.5, 2200, 0]], 4)]
    m34, z34 = render(cam, mkhd(fs34), 720, 480, 300, lanes_out=lanes_o)[:2]
    assert set(np.unique(lanes_o[0]).tolist()) == {0, 3, 4}

    def n3plus(lane_no):
        return sum(lb.endswith("lane3plus") for lb, *_ in hdmap_cvat.mask_shapes(m34, z34, [], classes_info(), lane_no))
    assert (n3plus(None), n3plus(lanes_o[0])) == (1, 2)

    # 12) signal_wait: 교차로(linkType 1) 앞 접근 링크의 교차로 쪽 50 m 만
    sw = render(cam, mkhd([link("P", [[1000, 2030, 0], [1000, 2110, 0]], 1, nodes=("a", "b")),  # 80 m
                           link("X", [[1000, 2110, 0], [1000, 2130, 0]], 1, link_type="1", nodes=("b", "c"))]),
                720, 480, 300)[1] & SIGNAL_WAIT
    assert sw[at(1000, 2065)] and sw[at(1000, 2105)]
    assert not sw[at(1000, 2050)] and not sw[at(1000, 2040)] and not sw[at(1000, 2122)]

    # 13) merge/diverge: 본선은 칠하지 않고 가장 오른쪽(램프) 링크만
    mz = render(cam, mkhd([
        link("MAIN", [[1000, 2030, 0], [1000, 2100, 0]], 1, nodes=("m0", "M")),
        link("RAMP", [[1015, 2040, 0], [1000, 2100, 0]], 2, nodes=("r0", "M")),
        link("R91", [[1030, 2050, 0], [1000, 2100, 0]], 91, nodes=("q0", "M")),  # laneNo ≥ 90 은 후보 아님
        link("OUT", [[1000, 2100, 0], [1000, 2180, 0]], 1, nodes=("M", "o1")),
    ], merge_nodes={"M"}), 720, 480, 300)[1]
    assert mz[at(1006.25, 2075)] & MERGE and not mz[at(1000, 2050)] & MERGE
    assert not mz[at(1015, 2075)] & MERGE and not mz[at(1000, 2150)] & MERGE
    assert not (mz & DIVERGE).any()
    dz = render(cam, mkhd([
        link("IN", [[1000, 2030, 0], [1000, 2100, 0]], 1, nodes=("i0", "D")),
        link("MAIN", [[1000, 2100, 0], [1000, 2180, 0]], 1, nodes=("D", "d1")),
        link("RAMP", [[1000, 2100, 0], [1015, 2160, 0]], 2, nodes=("D", "d2")),
    ], merge_nodes={"D"}), 720, 480, 300)[1]
    assert dz[at(1007.5, 2130)] & DIVERGE and not dz[at(1000, 2150)] & DIVERGE and not dz[at(1000, 2050)] & DIVERGE
    assert not (dz & MERGE).any()
    single = [link("IN", [[1000, 2030, 0], [1000, 2100, 0]], 1, nodes=("i0", "D")),
              link("RAMP", [[1000, 2100, 0], [1015, 2160, 0]], 2, nodes=("D", "d2"))]
    assert render(cam, mkhd(single, merge_nodes={"D"}), 720, 480, 300)[1].max() == DETECTION_AREA  # 나가는 링크 1개 → 없음

    # 14) classes.json
    info = json.loads(json.dumps(classes_info()))
    assert [c["id"] for c in info["semantic"]] == [*range(11), IGNORE]
    assert [z["bit"] for z in info["zones"]] == [1, 2, 4, 8]

    # 15) load_hdmap: laneNo/linkType, A1 nodeType 7 노드
    def dump_row(rid, typ, attr, blob=b"", zs="[]"):
        vals = [str(rid), "''", "''", "0x" + blob.hex(), f"'{zs}'", *["''"] * 5, f"'{typ}'",
                "'" + json.dumps(attr).replace("'", "\\'") + "'", "''"]
        return "(" + ",".join(vals) + ")"

    geom = b"\0\0\0\0" + ls
    rows = [
        dump_row(1, "A2_LINK", {"id": "LA", "laneNo": "2", "linkType": "6.0", "fromNodeId": "n1", "toNodeId": "N7"}, geom, "[0,0]"),
        dump_row(2, "A2_LINK", {"id": "LB", "laneNo": "", "linkType": 1}, geom, "[0,0]"),
        dump_row(3, "A1_NODE", {"id": "N7", "nodeType": "7"}),
        dump_row(4, "A1_NODE", {"id": "N1", "nodeType": "1"}),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "h.sql.gz"
        with gzip.open(dump, "wt", encoding="utf-8") as f:
            f.write("INSERT INTO `HDMAP_INFO` VALUES " + ",".join(rows) + ";\n")
        loaded = load_hdmap(dump, Path(tmp) / "c.pkl")
    by_id = {ft["id"]: ft for ft in loaded["feats"]}
    assert loaded["merge_nodes"] == {"N7"}, loaded["merge_nodes"]
    assert loaded["md"] == {MERGE: [], DIVERGE: []}  # N7 로 들어오는 링크 1개 → 없음
    assert (by_id["LA"]["lane_no"], by_id["LA"]["link_type"]) == (2, "6")
    assert (by_id["LB"]["lane_no"], by_id["LB"]["link_type"]) == (None, "1")
    assert code_str("1.5") != "1" and code_str(None) == "" and code_str(" 13 ") == "13"  # 정수와 같은 값만 코드로

    # 16) detection_area 본선: 화면에 목록 링크(linkType {1..6,13,14,99}, mapeye A2LinkRoiBuilder)가 있으면 그것만 칠한다
    def det_of(code, with_main=True):
        fs = [link("X", [[1000, 2010, 0], [1000, 2200, 0]], 1, link_type=code)]
        if with_main:
            fs.append(link("M", [[1030, 2010, 0], [1030, 2200, 0]], 1))
        d = render(cam, mkhd(fs), 720, 480, 300)[1] & DETECTION_AREA
        assert not with_main or d[at(1030, 2120)]
        return d
    for v in (*range(7, 13), 100, 300, None, "1.5", "abc"):
        assert not det_of(code_str(v))[at(1000, 2060)], v  # (b) 목록 링크와 함께면 300 등은 칠하지 않는다
    for v in (1, 2, 3, 4, 5, 6, 13, 14, 99, "1.0"):
        assert det_of(code_str(v))[at(1000, 2060)], v
    # 16b) 화면에 목록 링크가 없으면(다른 코드 체계 구간) 이전 규칙: 7~12 만 빼고 칠한다
    for v in (100, 104, 300, None, "abc"):
        assert det_of(code_str(v), with_main=False)[at(1000, 2060)], v  # (a) 300 만 있는 장면
    for v in range(7, 13):
        assert not det_of(code_str(v), with_main=False).any(), v  # (c) 되돌아가도 휴게소는 빠진다
    fb = render(cam, mkhd([link("O", [[1000, 2010, 0], [1000, 2200, 0]], 1, link_type="300"),
                           link("REST", [[1030, 2010, 0], [1030, 2200, 0]], 1, link_type="8")]), 720, 480, 300)[1]
    assert fb[at(1000, 2060)] & DETECTION_AREA and not fb[at(1030, 2120)] & DETECTION_AREA

    # 17) merge 는 전체 그래프에서 정한다: 검색 상자(max_range+100 = 160 m) 밖 노드에 붙은 화면 안 램프도 칠한다
    far_node = [
        link("RAMP", [[1015, 2050, 0], [1005, 2165, 0]], 2, nodes=("r0", "M")),  # 115 m, 화면 안에서 시작
        link("MAIN", [[1005, 2161, 0], [1005, 2165, 0]], 1, nodes=("m0", "M")),  # 상자 밖
        link("OUT", [[1005, 2165, 0], [1005, 2260, 0]], 1, nodes=("M", "o1")),   # 상자 밖
    ]
    fz = render(cam, mkhd(far_node, merge_nodes={"M"}), 720, 480, 60)[1]
    assert fz[at(1014.57, 2055)] & MERGE

    # 18) 합계 120 m 상한은 첫 링크에도: 150 m 램프는 노드 쪽 120 m 만
    long_ramp = [
        link("RAMP", [[1010, 2050, 0], [1010, 2186, 0], [1000, 2196, 0]], 2, nodes=("r0", "M")),  # 136 + 14.1 m
        link("MAIN", [[1000, 2100, 0], [1000, 2196, 0]], 1, nodes=("m0", "M")),
        link("OUT", [[1000, 2196, 0], [1000, 2300, 0]], 1, nodes=("M", "o1")),
    ]
    lz = render(cam, mkhd(long_ramp, merge_nodes={"M"}), 720, 480, 300)[1]
    assert lz[at(1010, 2090)] & MERGE and lz[at(1010, 2150)] & MERGE  # 노드에서 120 m 지점 = y 2080.1
    assert not lz[at(1010, 2070)] & MERGE and not lz[at(1010, 2055)] & MERGE
    # 진행 방향과 동서를 뒤집은 같은 모양의 분기 (남행, 램프가 오른쪽=서쪽): 노드에서 나가는 쪽 120 m
    rev = [{**ft, "parts": [(p * [-1, 1, 1] + [2000, 0, 0])[::-1] for p in ft["parts"]], "nodes": ft["nodes"][::-1]}
           for ft in long_ramp]
    rz = render(cam, mkhd(rev, merge_nodes={"M"}), 720, 480, 300)[1]
    assert rz[at(990, 2090)] & DIVERGE and rz[at(990, 2150)] & DIVERGE and not rz[at(990, 2070)] & DIVERGE
    assert not (rz & MERGE).any()

    # 18b) 여러 파트 링크: 파트 사이 20 m 간격은 칠하지 않고 120 m 길이에도 넣지 않는다 (40 + 67 m)
    gap = [
        {**link("RAMP", [[1008, 2025, 0], [1008, 2065, 0]], 2, nodes=("r0", "M")),
         "parts": [np.array([[1008, 2025, 0], [1008, 2065, 0]], float),
                   np.array([[1008, 2085, 0], [1008, 2135, 0], [1000, 2150, 0]], float)]},
        link("MAIN", [[1000, 2030, 0], [1000, 2150, 0]], 1, nodes=("m0", "M")),
        link("OUT", [[1000, 2150, 0], [1000, 2220, 0]], 1, nodes=("M", "o1")),
    ]
    gz = render(cam, mkhd(gap, merge_nodes={"M"}), 720, 480, 300)[1]
    assert gz[at(1008, 2045)] & MERGE and gz[at(1008, 2110)] & MERGE
    assert not gz[at(1008, 2075)] & MERGE  # 간격 한가운데
    assert gz[at(1008, 2028)] & MERGE      # 간격을 길이에 넣으면 시작 7 m 가 잘린다

    # 18c) 체인: 30 m 링크로 이어진 램프는 노드 쪽 첫 링크 + MAX_HOPS(2)개까지만 (합계 105 m < 120 m)
    chain = [
        link("R1", [[1015, 2130, 0], [1006, 2142, 0]], 2, nodes=("n1", "M")),  # 15 m
        link("R2", [[1015, 2100, 0], [1015, 2130, 0]], 2, nodes=("n2", "n1")),
        link("R3", [[1015, 2070, 0], [1015, 2100, 0]], 2, nodes=("n3", "n2")),
        link("R4", [[1015, 2040, 0], [1015, 2070, 0]], 2, nodes=("n4", "n3")),
        link("MAIN", [[1006, 2030, 0], [1006, 2142, 0]], 1, nodes=("m0", "M")),
        link("OUT", [[1006, 2142, 0], [1006, 2200, 0]], 1, nodes=("M", "o1")),
    ]
    cz = render(cam, mkhd(chain, merge_nodes={"M"}), 720, 480, 300)[1]
    assert cz[at(1015, 2115)] & MERGE and cz[at(1015, 2085)] & MERGE  # R2, R3 (체인)
    assert not cz[at(1015, 2055)] & MERGE and not cz[at(1006, 2060)] & MERGE  # R4 (hop 초과), 본선
    assert CHAIN_MAX_HOPS == 2

    # 18d) 가장 오른쪽은 방향각으로: 짧은 60° 선분(A)이 긴 30° 선분(B)보다 오른쪽.
    #      정규화하지 않은 외적은 -0.87 vs -5 로 B 를 고른다
    a60 = link("A", [[1000, 2100, 0], [1000.866, 2100.5, 0], [1010, 2110, 0]], 2)
    b30 = link("B", [[1000, 2100, 0], [1005, 2108.66, 0], [1010, 2130, 0]], 2)
    assert _rightmost([b30, a60], np.array([0.0, 1.0]), True)["id"] == "A"

    # 19) render → CVAT 도형 → XML → 재래스터화: 원본에 없던 lane_marking 이 생기지 않는다
    #     (300 m 범위의 투영 폭 < 1px 조각, ignore 구간, 카메라 뒤 구간은 polyline 에서도 빠진다)
    info = classes_info()
    rt_feats = feats[:7] + [feat("B2_SURFACELINEMARK", "503", "b5", [[1006, 1990, 0], [1006, 2400, 0]], "L2", "")]
    lines = []
    rmask, rzones, _, _ = render(cam, mkhd(rt_feats), 720, 480, 300, lines_out=lines)
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "a.xml"
        hdmap_cvat.write_xml(xml, [("a.jpg", 720, 480, hdmap_cvat.mask_shapes(rmask, rzones, lines, info))])
        sem2 = hdmap_cvat.rasterize(hdmap_cvat.read_xml(xml)[0][3], 720, 480, info)[0]
    near = cv2.dilate((rmask == LANE_MARKING).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    assert (sem2 == LANE_MARKING).sum() > 0 and ((sem2 == LANE_MARKING) & ~near).sum() == 0, \
        ((sem2 == LANE_MARKING) & ~near).sum()
    im = np.zeros((10, 10), np.uint8)
    im[:, 5:] = IGNORE
    uv = np.array([[0, 1], [2, 1], [4, 1], [6, 1], [8, 1], [np.inf, 1]], float)
    runs = drawn_runs(uv, np.array([1, 1, 1, 1, 1], bool), im)  # IGNORE 위 점과 무한대 점에서 끊긴다
    assert [r.tolist() for r in runs] == [[[0, 1], [2, 1], [4, 1]]], runs
    assert drawn_runs(uv, np.array([1, 0, 1, 1, 1], bool), np.zeros((10, 10), np.uint8))[0].tolist() == [[0, 1], [2, 1]]
    # 선분 끝점이 아니라 경계에서 자른다: XML 좌표 자체가 ignore 밖, 그 클래스로 칠한 자리 위에 있어야 한다
    bm = np.zeros((100, 200), np.uint8)
    bm[47:54, 10:191] = LANE_MARKING
    seg = np.array([[10.0, 50], [190, 50]])

    def xml_lines(m):
        runs = drawn_runs(seg, np.array([True]), m, (LANE_MARKING,))
        with tempfile.TemporaryDirectory() as tmp:
            hdmap_cvat.write_xml(Path(tmp) / "b.xml", [("b.jpg", 200, 100, hdmap_cvat.mask_shapes(
                m, np.zeros_like(m), [(LANE_MARKING, r) for r in runs], info))])
            got = [p for _, kind, p, _ in hdmap_cvat.read_xml(Path(tmp) / "b.xml")[0][3] if kind == "polyline"]
        for p in got:
            r = np.round(p).astype(int)
            assert (m[r[:, 1], r[:, 0]] != IGNORE).all() and (m[r[:, 1], r[:, 0]] == LANE_MARKING).all(), p
        return got
    mid = bm.copy()
    mid[:, 90:110] = IGNORE  # (a) 가운데만 ignore → 둘로 나뉜다
    got = xml_lines(mid)
    assert len(got) == 2 and min(p[:, 0].max() for p in got) < 90 and max(p[:, 0].min() for p in got) > 109, got
    end = bm.copy()
    end[:, 150:] = IGNORE  # (b) 한쪽 끝만 ignore → 유효한 쪽이 남는다
    got = xml_lines(end)
    assert len(got) == 1 and got[0][:, 0].min() <= 11 and got[0][:, 0].max() >= 148, got
    stop = bm.copy()
    stop[40:60, 60:70] = STOP_LINE  # 다른 클래스가 덮은 자리에서도 끊긴다
    assert len(xml_lines(stop)) == 2
    # 규칙 변경: 예전엔 위에 그린 정지선 자리까지 이어 1개였다. 이제 render 도 자기 클래스만 보므로
    # 정지선 클래스만으로 자르면 정지선이 덮은 짧은 구간 하나만 남는다
    assert len(drawn_runs(seg, np.array([True]), stop, (STOP_LINE,))) == 1

    # 19b) 실제 render 경로: 차선(b1, x=1000)이 정지선(b4, y=2030)과 교차하는 장면.
    #      polyline 은 자기 클래스로 칠한 구간만 낸다 → 차선은 정지선 앞뒤로 나뉘고 정지선은 그대로
    cl = []
    cmask, czones, _, _ = render(cam, mkhd(feats[:7]), 720, 480, 300, lines_out=cl)
    with tempfile.TemporaryDirectory() as tmp:
        xml = Path(tmp) / "c.xml"
        hdmap_cvat.write_xml(xml, [("c.jpg", 720, 480, hdmap_cvat.mask_shapes(cmask, czones, cl, info))])
        shapes = hdmap_cvat.read_xml(xml)[0][3]
    by = defaultdict(list)
    for label, kind, p, _ in shapes:
        if kind == "polyline":
            by[label].append(np.round(p).astype(int))
    sv, su = at(1000, 2030)
    assert cmask[sv, su] == STOP_LINE  # 교차점은 정지선이 덮는다
    for p in by["lane_marking"]:  # (a) 실제 내보내기 조건(자기 클래스, ignore 아님)과 같은 조건
        assert (cmask[p[:, 1], p[:, 0]] == LANE_MARKING).all(), p
    b1 = [p for p in by["lane_marking"] if (np.abs(p[:, 0] - su) < 15).all()]
    assert any(p[:, 1].min() > sv for p in b1) and any(p[:, 1].max() < sv for p in b1), b1  # (b) 앞뒤로 나뉜다
    assert any(((np.abs(p[:, 0] - su) < 3) & (np.abs(p[:, 1] - sv) <= 1)).any()
               or (p[:, 0].min() < su < p[:, 0].max() and np.abs(p[:, 1] - sv).max() <= 2)
               for p in by["stop_line"]), by["stop_line"]  # (c) 정지선은 교차점을 지난다

    # 19c) 원거리 1 px 폭 사선 차선: 반올림 끊김을 메워 polyline 1개, 5 px 미만 조각 없음
    thin = np.zeros((480, 720), np.uint8)
    cv2.line(thin, (20, 450), (700, 40), LANE_MARKING, 1)
    diag = np.array([[20.0, 450.6], [360, 245.6], [700, 40.6]])  # 중심선이 래스터와 0.6 px 어긋난다
    runs = drawn_runs(diag, np.array([True, True]), thin, (LANE_MARKING,))
    assert len(runs) == 1 and line_len(runs[0]) > 780, [line_len(r) for r in runs]
    thin[:, 300:304] = IGNORE  # ignore 는 메우지 않는다
    assert len(drawn_runs(diag, np.array([True, True]), thin, (LANE_MARKING,))) == 2
    thin[:, 300:304] = 0
    thin[:, 500:502] = STOP_LINE  # 2 px 정지선도 메우지 않는다 (19b 와 같은 규칙)
    assert len(drawn_runs(diag, np.array([True, True]), thin, (LANE_MARKING,))) == 2
    assert all(line_len(r) >= MIN_LINE_PX for _, r in lines) and all(line_len(r) >= MIN_LINE_PX for _, r in cl)

    # 20) --overwrite 는 cvat_imported.txt(검수 반영 기록)도 지운다
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "cvat_imported.txt").write_text("old\n")
        prepare_out(Path(tmp), overwrite=True)
        assert not (Path(tmp) / "cvat_imported.txt").exists()

    # 21) (a) 탈락했지만 mask 가 있는 이미지는 rejected/ 와 cvat/<region>_fail 로, 통과분과 섞이지 않는다.
    #     mask 가 없는 탈락은 아무것도 쓰지 않는다. --overwrite 는 rejected/, cvat_moved.csv 도 지운다
    with tempfile.TemporaryDirectory() as tmp:
        out, cv = Path(tmp), {}
        jraw = cv2.imencode(".jpg", np.full((480, 720, 3), 90, np.uint8))[1].tobytes()
        jimg = cv2.imdecode(np.frombuffer(jraw, np.uint8), cv2.IMREAD_COLOR)
        for stem, split, ok_, m_ in (("P", "train", 1, rmask), ("F", "val", 0, rmask), ("N", "test", 0, None)):
            save_one(out, {"stem": stem, "split": split, "ok": ok_}, "R", jraw, jimg, m_,
                     None if m_ is None else rzones, lines, info, cv)
        write_cvat(out, cv)
        assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
            "cvat/R/annotations.xml", "cvat/R/images.zip", "cvat/R_fail/annotations.xml", "cvat/R_fail/images.zip",
            "overlays/fail/F.jpg", "overlays/pass/P.jpg",
            "rejected/images/F.jpg", "rejected/masks/F.png", "rejected/zones/F.png",
            "train/images/P.jpg", "train/masks/P.png", "train/zones/P.png"]
        for pkg, stem in (("R", "P"), ("R_fail", "F")):
            assert zipfile.ZipFile(out / "cvat" / pkg / "images.zip").namelist() == [f"{stem}.jpg"]
            (item,) = hdmap_cvat.read_xml(out / "cvat" / pkg / "annotations.xml")
            assert item[0] == f"{stem}.jpg" and item[3] and all(s[1] != "tag" for s in item[3])  # 태그 없이 내보냄
        assert (cv2.imread(str(out / "rejected" / "masks" / "F.png"), cv2.IMREAD_GRAYSCALE) == rmask).all()
        (out / "cvat_moved.csv").write_text("stem,from,to\n")
        prepare_out(out, overwrite=True)
        assert not any(out.iterdir())

    hdmap_cvat.selfcheck(classes_info(), overlay)
    print("selfcheck OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selfcheck", action="store_true", help="내장 점검만 실행")
    ap.add_argument("--db-dump", nargs="+", type=Path, help="본부별 mapeye-db-*.tgz (여러 개 가능)")
    ap.add_argument("--hdmap-dump", type=Path, help="HDMAP_INFO.sql.gz")
    ap.add_argument("--out", type=Path, help="출력 폴더 (예: data/hdmap_proj_v2)")
    ap.add_argument("--import-cvat", type=Path,
                    help="검수한 CVAT annotations.xml 또는 export zip. --out 데이터셋의 해당 이미지 masks/zones/overlays 를 다시 쓴다")
    ap.add_argument("--limit", type=int, default=0, help="캘리브된 preset 중 앞의 N개만 처리 (파일럿용)")
    ap.add_argument("--overwrite", action="store_true", help="출력 폴더의 이전 산출물을 지우고 다시 만든다")
    ap.add_argument("--road-pred-dir", type=Path, help="<stem>.png road 예측 마스크 폴더 (있으면 IoU 필터 적용)")
    ap.add_argument("--max-range", type=float, default=300.0, help="카메라에서 이 거리(m) 밖은 그리지 않고 ignore")
    ap.add_argument("--min-road-frac", type=float, default=0.03, help="화면에서 도로 계열이 차지해야 하는 최소 비율")
    ap.add_argument("--min-road-iou", type=float, default=0.5, help="--road-pred-dir 사용 시 최소 IoU")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
        return
    if a.import_cvat:
        if not a.out or not a.import_cvat.exists():
            ap.error("--import-cvat 에는 있는 파일과 --out <데이터셋 폴더> 가 필요합니다")
        hdmap_cvat.import_cvat(a.import_cvat, a.out, classes_info(), overlay)
        return
    if not (a.db_dump and a.hdmap_dump and a.out):
        ap.error("--db-dump, --hdmap-dump, --out 이 모두 필요합니다")
    for path in (*a.db_dump, a.hdmap_dump):
        if not path.exists():
            ap.error(f"파일이 없습니다: {path}")

    prepare_out(a.out, a.overwrite)
    # 캐시 이름에 덤프 크기를 넣는다: 다른 HD맵 덤프(예: 국도)를 주면 캐시가 따로 생긴다.
    # v5: md 항목이 (id, 선) 에서 (id, 파트 목록) 으로 바뀌었다. v4 캐시는 읽지 않는다.
    hd = load_hdmap(a.hdmap_dump, a.out.parent / f"hdmap_cache_v5_{a.hdmap_dump.stat().st_size}.pkl")
    info = classes_info()
    (a.out / "classes.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    write_bytes(a.out / "cvat" / "labels.json",
                json.dumps(hdmap_cvat.labels_spec(info), ensure_ascii=False, indent=2).encode())
    cvat = {}  # 패키지(region, region_fail) → (images.zip, [(name, w, h, shapes)])

    jobs, seen = [], set()
    for dump in a.db_dump:
        region, meta, presets = load_cameras(dump)
        for p in presets:
            key = (p["cctvId"], p["presetId"] or p["id"])
            if key not in seen:
                seen.add(key)
                jobs.append((region, meta.get(p["cctvId"]), p))
    # 해시 순서: --limit 표본이 한 노선에 몰리지 않고, 실행할 때마다 같다.
    jobs.sort(key=lambda j: hashlib.md5(f"{j[2]['cctvId']}|{j[2]['presetId']}".encode()).hexdigest())
    if a.limit:
        jobs = [j for j in jobs if j[2]["enabled"] == 1 and j[2]["status"] == "CALIBRATED"][:a.limit]

    reasons = Counter()
    with (a.out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        writer.writeheader()
        for i, (region, meta_xy, p) in enumerate(jobs, 1):
            lines = []
            lanes = []
            rec, raw, img, mask, zones = build_one(p, meta_xy, hd, a, lines, lanes)
            rec["region"] = region
            writer.writerow(rec)
            reasons[rec["reason"] or "ok"] += 1
            save_one(a.out, rec, region, raw, img, mask, zones, lines, info, cvat, lanes[0] if lanes else None)
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}")

    write_cvat(a.out, cvat)
    print(f"처리 {len(jobs)}건, 통과 {reasons['ok']}건 → {a.out}")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
