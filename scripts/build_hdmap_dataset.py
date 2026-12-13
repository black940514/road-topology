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


# ── 클래스 매핑 ───────────────────────────────────────────────────────────
ROAD, LANE, CENTER_LINE, STOP_LINE, CROSSWALK = 1, 2, 3, 4, 5
B2_KIND_CLASS = {"503": LANE, "506": LANE, "501": CENTER_LINE, "530": STOP_LINE}
B2_WIDTH_M = {LANE: 0.15, CENTER_LINE: 0.15, STOP_LINE: 0.40}
CROSSWALK_KIND = "5321"
DEFAULT_HALF_LANE_M = 1.8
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
def load_hdmap(dump, cache):
    """HDMAP_INFO 덤프에서 A2/B2/B3(횡단보도) 피처를 읽는다. 결과는 cache 에 pickle 로 저장한다."""
    if cache.exists() and cache.stat().st_mtime >= dump.stat().st_mtime:
        with cache.open("rb") as f:
            return pickle.load(f)
    feats, skipped = [], Counter()
    with gzip.open(dump, "rt", encoding="utf-8", errors="replace") as f:
        for row in iter_rows(f, "HDMAP_INFO"):
            if not (isinstance(row, list) and len(row) == 13):
                sys.exit(f"{dump}: HDMAP_INFO 덤프 형식이 예상과 다릅니다 (컬럼 목록 없는 INSERT, 13컬럼이어야 함)")
            typ = row[10]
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
            })
    if not feats:
        sys.exit(f"{dump}: 남은 HD맵 피처가 0개입니다 (건너뜀: {dict(skipped)})")
    bbox = np.array([
        [min(p[:, 0].min() for p in ft["parts"]), min(p[:, 1].min() for p in ft["parts"]),
         max(p[:, 0].max() for p in ft["parts"]), max(p[:, 1].max() for p in ft["parts"])]
        for ft in feats
    ])
    hd = {"feats": feats, "bbox": bbox}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as f:
        pickle.dump(hd, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"HD맵 피처 {len(feats):,}개 로드 (건너뜀: {dict(skipped)}) → 캐시 {cache}")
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


def render(cam, hd, w, h, max_range):
    """카메라 주변 HD맵을 (h,w) 마스크로 그린다.

    반환: (마스크, max_range 안의 링크 점 (n,3), 선택된 피처 수)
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

    mask = np.zeros((h, w), np.uint8)
    for ft in links:  # road
        half = road_half_width(ft, lines_by_link)
        for part in ft["parts"]:
            draw_strip(mask, cam, part, half, ROAD, max_range, min_px=0)
    for ft in marks:  # crosswalk
        for part in ft["parts"]:
            draw_polygon(mask, cam, part, CROSSWALK, max_range)
    for cls in (LANE, CENTER_LINE, STOP_LINE):  # 뒤에 그린 것이 덮는다
        for ft in lines:
            if B2_KIND_CLASS.get(ft["kind"]) == cls:
                for part in ft["parts"]:
                    draw_strip(mask, cam, part, B2_WIDTH_M[cls] / 2, cls, max_range)

    link_pts = np.concatenate([densify(p) for ft in links for p in ft["parts"]]) if links else np.zeros((0, 3))
    link_pts = link_pts[np.hypot(link_pts[:, 0] - cam.x, link_pts[:, 1] - cam.y) <= max_range]
    if len(link_pts):
        far_ignore(mask, cam, float(np.median(link_pts[:, 2])), max_range)
    return mask, link_pts, len(feats)


# ── 필터와 저장 ───────────────────────────────────────────────────────────
def split_of(cctv_id):
    """cctvId 해시로 split 을 정한다 (약 80/10/10). 같은 카메라는 항상 같은 split."""
    bucket = int(hashlib.md5(cctv_id.encode()).hexdigest(), 16) % 10
    return "val" if bucket == 0 else "test" if bucket == 1 else "train"


def road_iou(mask, pred_path):
    """투영 road(1~5)와 예측 road(0 이 아닌 픽셀)의 IoU. 예측 파일이 없으면 nan."""
    pred = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
    if pred is None:
        return float("nan")
    pred = cv2.resize(pred, mask.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
    valid = mask != IGNORE
    gt = (mask > 0) & valid
    pred &= valid
    union = (gt | pred).sum()
    return float((gt & pred).sum() / union) if union else float("nan")


def build_one(p, meta_xy, hd, a):
    """preset 한 행을 처리한다. 반환: (manifest 행, 프레임 원본 바이트, 영상, 마스크)."""
    stem = re.sub(r"[^A-Za-z0-9._()-]", "_", f"{p['cctvId']}__{p['presetId'] or p['id']}")
    rec = dict.fromkeys(MANIFEST_COLS, "")
    rec.update(cctvId=p["cctvId"], presetId=p["presetId"], stem=stem, split=split_of(p["cctvId"]), ok=0)

    need = ("cameraFov", "cameraRotationPitch", "cameraRotationYaw", "calibX", "calibY", "calibZ", "referenceFrame")
    if p["enabled"] != 1 or p["status"] != "CALIBRATED" or any(p[k] is None for k in need):
        rec["reason"] = "not_calibrated"
        return rec, None, None, None
    rec["fov"] = p["cameraFov"]
    raw = base64.b64decode(p["referenceFrame"].split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        rec["reason"] = "bad_frame"
        return rec, None, None, None

    reasons = []
    if not 2.0 <= p["cameraFov"] <= 120.0:
        rec["reason"] = "bad_fov"
        return rec, raw, img, None
    if meta_xy is None or None in meta_xy:
        reasons.append("no_meta_position")
    else:
        dist = float(np.hypot(p["calibX"] - meta_xy[0], p["calibY"] - meta_xy[1]))
        rec["cam_dist_m"] = round(dist, 1)
        if dist > a.max_cam_dist:
            reasons.append("borrowed_calib")

    h, w = img.shape[:2]
    cam = Camera(
        fov=p["cameraFov"], pitch=p["cameraRotationPitch"], yaw=p["cameraRotationYaw"],
        roll=p["cameraRotationRoll"] or 0, x=p["calibX"], y=p["calibY"], z=p["calibZ"],
        w=p["imageWidth"] or w, h=p["imageHeight"] or h,
    )
    mask, link_pts, n_feats = render(cam, hd, w, h, a.max_range)
    rec["n_feats"] = n_feats
    rec["road_frac"] = round(float(((mask > 0) & (mask != IGNORE)).mean()), 4)
    rec["lane_px"] = int(np.isin(mask, (LANE, CENTER_LINE)).sum())
    if len(link_pts):
        rec["cam_height_m"] = round(float(cam.z - np.median(link_pts[:, 2])), 2)
    if rec["road_frac"] < a.min_road_frac:
        reasons.append("no_road")
    if rec["lane_px"] == 0:
        reasons.append("no_lane")

    err = h_error_px(cam, p["homographyMatrix"], link_pts)
    if not np.isnan(err):
        rec["h_err_px"] = round(err, 2)
        if err > a.max_h_err:
            reasons.append("h_mismatch")

    if a.road_pred_dir is not None:
        iou = road_iou(mask, a.road_pred_dir / f"{stem}.png")
        if not np.isnan(iou):
            rec["road_iou"] = round(iou, 3)
            if iou < a.min_road_iou:
                reasons.append("low_road_iou")

    rec["reason"] = ",".join(reasons)
    rec["ok"] = int(not reasons)
    return rec, raw, img, mask


_PALETTE = np.zeros((256, 3), np.uint8)  # BGR
_PALETTE[ROAD] = (128, 128, 128)
_PALETTE[LANE] = (255, 255, 255)
_PALETTE[CENTER_LINE] = (0, 200, 255)
_PALETTE[STOP_LINE] = (0, 0, 255)
_PALETTE[CROSSWALK] = (255, 0, 255)
_PALETTE[IGNORE] = (80, 0, 0)


def overlay(img, mask):
    """검수용: 마스크를 영상 위에 반투명으로 얹는다."""
    blend = (0.5 * img + 0.5 * _PALETTE[mask]).astype(np.uint8)
    return np.where((mask > 0)[..., None], blend, img)


OUT_ITEMS = ("train", "val", "test", "overlays", "manifest.csv")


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
        feat("A2_LINK", "", "L1", [[998.2, 2010, 0], [998.2, 2200, 0]]),
        feat("A2_LINK", "", "L2", [[1001.8, 2010, 0], [1001.8, 2200, 0]]),
        feat("B2_SURFACELINEMARK", "503", "b1", [[1000, 2010, 0], [1000, 2200, 0]], "L1", "L2"),
        feat("B2_SURFACELINEMARK", "501", "b2", [[996.4, 2010, 0], [996.4, 2200, 0]], "", "L1"),
        feat("B2_SURFACELINEMARK", "505", "b3", [[1003.6, 2010, 0], [1003.6, 2200, 0]], "L2", ""),
        feat("B2_SURFACELINEMARK", "530", "b4", [[996.4, 2030, 0], [1003.6, 2030, 0]]),
        feat("B3_SURFACEMARK", "5321", "c1", [[996.4, 2040, 0], [1003.6, 2040, 0], [1003.6, 2044, 0], [996.4, 2044, 0]]),
        feat("A2_LINK", "", "FAR", [[5000, 5000, 0], [5000, 5100, 0]]),
    ]
    hd = {"feats": feats, "bbox": np.array([[*f["parts"][0][:, :2].min(0), *f["parts"][0][:, :2].max(0)] for f in feats])}
    mask, link_pts, n = render(cam, hd, 720, 480, 100)
    assert n == 7  # FAR 는 선택되지 않음
    assert set(np.unique(mask).tolist()) == {0, 1, 2, 3, 4, 5, IGNORE}
    assert len(link_pts) and np.hypot(link_pts[:, 0] - cam.x, link_pts[:, 1] - cam.y).max() <= 100
    assert mask[470, 360] == 2 and mask[470, 330] == 1  # 화면 아래 중앙 = 차선, 그 옆 = 도로

    # 7) split 은 cctvId 만으로 정해진다
    assert split_of("C-0010-0539E") == split_of("C-0010-0539E")
    assert {split_of(str(i)) for i in range(200)} == {"train", "val", "test"}

    # 8) build_one: 필터 사유
    a = argparse.Namespace(max_range=100.0, max_cam_dist=100.0, max_h_err=5.0, min_road_frac=0.03,
                           min_road_iou=0.5, road_pred_dir=None)
    ok, buf = cv2.imencode(".jpg", np.full((480, 720, 3), 90, np.uint8))
    frame = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    preset = {"id": 1, "cctvId": "CAM", "presetId": "p1", "enabled": 1, "status": "CALIBRATED",
              "imageWidth": 720, "imageHeight": 480, "homographyMatrix": None, "cameraFov": 30,
              "cameraRotationPitch": -10, "cameraRotationYaw": 0, "cameraRotationRoll": 0,
              "calibX": 1000, "calibY": 2000, "calibZ": 10, "referenceFrame": frame}
    rec, raw, img, m = build_one(preset, (1000, 2000), hd, a)
    assert rec["ok"] == 1 and rec["reason"] == "" and m.shape == (480, 720) and raw[:2] == b"\xff\xd8", rec
    assert abs(rec["cam_height_m"] - 10) < 1e-6
    assert build_one({**preset, "enabled": 0}, (1000, 2000), hd, a)[0]["reason"] == "not_calibrated"
    assert build_one({**preset, "cameraFov": 1.0}, (1000, 2000), hd, a)[0]["reason"] == "bad_fov"
    assert build_one(preset, None, hd, a)[0]["reason"] == "no_meta_position"
    assert build_one(preset, (1000, 2500), hd, a)[0]["reason"] == "borrowed_calib"
    far = build_one({**preset, "calibX": 9000, "calibY": 9000}, (9000, 9000), hd, a)[0]
    assert far["ok"] == 0 and "no_road" in far["reason"]

    # 9) 터널: 카메라가 있는 굴(가장 가까운 링크와 이어진 링크)만 남긴다
    def tlink(fid, pts, left="", right="", nodes=("", ""), road_type="2"):
        return {**feat("A2_LINK", "", fid, pts, left, right), "road_type": road_type, "nodes": nodes}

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
    with_filter, _, _ = render(cam, thd, 720, 480, 300)
    for ft in tfeats:
        ft["road_type"] = "1"
    without_filter, _, _ = render(cam, thd, 720, 480, 300)
    for cls in (ROAD, LANE):
        assert (with_filter == cls).sum() < (without_filter == cls).sum(), cls  # 옆 굴과 참조 없는 선이 빠짐
    assert (with_filter == LANE).sum() > 0 and with_filter[470, 360] == LANE  # 자기 굴 차선은 남음

    print("selfcheck OK")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selfcheck", action="store_true", help="내장 점검만 실행")
    ap.add_argument("--db-dump", nargs="+", type=Path, help="본부별 mapeye-db-*.tgz (여러 개 가능)")
    ap.add_argument("--hdmap-dump", type=Path, help="HDMAP_INFO.sql.gz")
    ap.add_argument("--out", type=Path, help="출력 폴더 (예: data/hdmap_proj_v1)")
    ap.add_argument("--limit", type=int, default=0, help="캘리브된 preset 중 앞의 N개만 처리 (파일럿용)")
    ap.add_argument("--overwrite", action="store_true", help="출력 폴더의 이전 산출물을 지우고 다시 만든다")
    ap.add_argument("--road-pred-dir", type=Path, help="<stem>.png road 예측 마스크 폴더 (있으면 IoU 필터 적용)")
    ap.add_argument("--max-range", type=float, default=300.0, help="카메라에서 이 거리(m) 밖은 그리지 않고 ignore")
    ap.add_argument("--max-cam-dist", type=float, default=100.0, help="CCTV 위치와 calibX/Y 의 허용 거리(m)")
    ap.add_argument("--max-h-err", type=float, default=5.0, help="자세와 homography 의 허용 차이(px)")
    ap.add_argument("--min-road-frac", type=float, default=0.03, help="화면에서 도로 계열이 차지해야 하는 최소 비율")
    ap.add_argument("--min-road-iou", type=float, default=0.5, help="--road-pred-dir 사용 시 최소 IoU")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
        return
    if not (a.db_dump and a.hdmap_dump and a.out):
        ap.error("--db-dump, --hdmap-dump, --out 이 모두 필요합니다")
    for path in (*a.db_dump, a.hdmap_dump):
        if not path.exists():
            ap.error(f"파일이 없습니다: {path}")

    prepare_out(a.out, a.overwrite)
    # 캐시 이름에 덤프 크기를 넣는다: 다른 HD맵 덤프(예: 국도)를 주면 캐시가 따로 생긴다.
    hd = load_hdmap(a.hdmap_dump, a.out.parent / f"hdmap_cache_v2_{a.hdmap_dump.stat().st_size}.pkl")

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
            rec, raw, img, mask = build_one(p, meta_xy, hd, a)
            rec["region"] = region
            writer.writerow(rec)
            reasons[rec["reason"] or "ok"] += 1
            if mask is not None:
                verdict = "pass" if rec["ok"] else "fail"
                jpg = cv2.imencode(".jpg", overlay(img, mask))[1].tobytes()
                write_bytes(a.out / "overlays" / verdict / f"{rec['stem']}.jpg", jpg)
            if rec["ok"]:
                split = a.out / rec["split"]
                frame = raw if raw[:2] == b"\xff\xd8" else cv2.imencode(".jpg", img)[1].tobytes()
                write_bytes(split / "images" / f"{rec['stem']}.jpg", frame)
                write_bytes(split / "masks" / f"{rec['stem']}.png", cv2.imencode(".png", mask)[1].tobytes())
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}")

    print(f"처리 {len(jobs)}건, 통과 {reasons['ok']}건 → {a.out}")
    for reason, count in reasons.most_common():
        print(f"  {reason}: {count}")


if __name__ == "__main__":
    main()
