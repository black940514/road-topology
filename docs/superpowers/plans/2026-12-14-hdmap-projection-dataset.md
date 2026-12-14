# HD맵 투영 segmentation 데이터셋 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** mapeye DB 덤프(캘리브 preset + 기준 프레임)와 `HDMAP_INFO` 덤프에서, HD맵을 영상에 투영한 6클래스 segmentation 데이터셋 `data/hdmap_proj_v1`을 만든다.

**Architecture:** 스크립트 하나(`scripts/build_hdmap_dataset.py`)가 SQL 덤프를 직접 파싱하고, mapeye와 같은 핀홀 식(FOV + pitch/yaw/roll + 카메라 UTM 위치)으로 HD맵 선·면을 투영해 마스크를 그린다. 품질 필터를 통과한 preset만 `train|val|test`에 저장하고, 모든 preset의 지표와 탈락 사유를 `manifest.csv`에 남긴다. 검증은 스크립트 안의 `--selfcheck`(assert)와 20대 파일럿 오버레이 육안 검수로 한다.

**Tech Stack:** Python 3.13 (`.venv/bin/python`), numpy 2.4, opencv-python 4.13. 새 의존성 없음.

**설계 문서:** `docs/superpowers/specs/2026-12-14-hdmap-projection-dataset-design.md`

## Global Constraints

- 244서버(`192.168.0.244`)에는 어떤 쓰기도 하지 않는다. 이 계획은 로컬 덤프만 쓴다.
- `CCTV_META`에서는 `cctvId`, `utmX`, `utmY`만 읽는다. `rtspUrl`, `ptzUser`, `ptzPassword` 등은 메모리에 올리지도 내보내지도 않는다.
- 마스크는 단일 채널 PNG, 값은 `{0,1,2,3,4,5,255}`뿐이다. 클래스 ID는 `src/road_topology/core/types.py`의 `CLASS_NAMES` 순서(`background, road, lane, center_line, stop_line, crosswalk`)를 따른다.
- 투영은 mapeye 규약을 그대로 쓴다: UTM (동, 북, 고도) → (동, 고도, −북), `R = Ry(yaw)·Rx(pitch)·Rz(roll)`의 전치, 카메라는 −Z를 봄, `f = (H/2)/tan(FOV/2)`, 주점은 영상 중심. DB의 `rotationVector`, `translationVector`, `cameraMatrix`는 쓰지 않는다.
- 새 패키지를 추가하지 않는다 (`pyproject.toml` 수정 금지).
- `data/`는 `.gitignore` 대상이다. 데이터셋 산출물은 커밋하지 않는다.
- 커밋은 이 계획이 만든 파일만 `git add <경로>`로 올린다. 작업 트리에 관계없는 미커밋 변경이 많으므로 `git add -A`, `git add .`는 쓰지 않는다.
- 모든 명령은 저장소 루트(`/Volumes/Extreme SSD/Bamboos/04_2026_withcharlie/road_topology`)에서 실행한다.

## 입력 파일 (로컬)

```bash
DB="/Volumes/Extreme SSD/Bamboos/AI_CCTV/인빅test/db-old-20261208b/mapeye-db-busan-20261208_1744.tgz"
HD="/Volumes/Extreme SSD/Bamboos/AI_CCTV/인빅test/mapeye-hdmap-20261204b/HDMAP_INFO.sql.gz"
```

덤프 형식 (확인된 사실):

- `HDMAP_INFO.sql.gz`: mysqldump, 컬럼 목록 없는 `INSERT INTO \`HDMAP_INFO\` VALUES (...),(...);` 443줄. 컬럼 순서는 `HDMAP_ID, INFO_CRET_DTTM, INFO_ALTR_DTTM, GMTR_2D_INFO, GMTR_Z_INFO, BBOX, MIN_ROW, MAX_ROW, MIN_CLMN, MAX_CLMN, HDMAP_TYPE_CTNT, HDMAP_ATRB_CTNT, HDMAP_STND_VRSN_NM`.
- `GMTR_2D_INFO`: `0x` 16진수. 앞 4바이트 SRID(0) + WKB. 선은 MultiLineString(타입 5), 면은 Polygon(타입 3). 좌표는 UTM52N.
- `GMTR_Z_INFO`: `'[53.733,58.712,...]'` 꼭짓점 순서의 고도 목록.
- `HDMAP_ATRB_CTNT`: JSON 문자열. `B2`는 `kind`, `type`, `l_LinkId`, `r_LinkId`, `id`. `A2`는 `id` 등. `B3`는 `kind`.
- 본부 tgz: `mapeye-db-<날짜>/<TABLE>.sql.gz`. 컬럼 목록이 있는 `INSERT INTO \`CALIB_PRESET\` (\`id\`, ...) VALUES (...)` 형식.
- `CALIB_PRESET.referenceFrame`: `data:image/jpeg;base64,...`.

## File Structure

| 파일 | 역할 |
|---|---|
| `scripts/build_hdmap_dataset.py` (신규) | 덤프 파싱, 투영, 래스터화, 필터, 저장, `--selfcheck` 전부 |
| `docs/superpowers/specs/2026-12-14-hdmap-projection-dataset-design.md` (수정) | 파일럿에서 확정한 값 기록 (Task 4) |

테스트 파일은 따로 두지 않는다. 설계대로 스크립트의 `selfcheck()`가 유일한 자동 점검이다.

---

### Task 1: 브랜치, SQL 덤프 파서, geometry 파서

**Files:**
- Create: `scripts/build_hdmap_dataset.py`

**Interfaces:**
- Produces:
  - `iter_rows(lines: Iterable[str], table: str, keep: tuple[str, ...] | None = None) -> Iterator[dict | list]`: 컬럼 목록이 있으면 dict(`keep`이 있으면 그 컬럼만), 없으면 list.
  - `parse_mysql_geom(blob: bytes) -> list[np.ndarray]`: 각 원소는 `(n, 2)` float64. Polygon은 외곽 링만.
  - `attach_z(parts: list[np.ndarray], zs: list) -> list[np.ndarray] | None`: 각 원소 `(n, 3)`. 유효한 z가 없으면 `None`.
  - `selfcheck() -> None`, `main() -> None`

- [ ] **Step 1: 브랜치 생성**

```bash
git checkout -b feat/hdmap-proj-dataset
```

- [ ] **Step 2: 실패하는 selfcheck와 뼈대 작성**

`scripts/build_hdmap_dataset.py`를 아래 내용으로 만든다. 파서 함수는 아직 없다.

```python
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
```

- [ ] **Step 3: 실패 확인**

Run: `.venv/bin/python scripts/build_hdmap_dataset.py --selfcheck`
Expected: `NameError: name 'iter_rows' is not defined`

- [ ] **Step 4: 파서 구현**

`IGNORE = 255` 줄 아래, `selfcheck()` 위에 추가한다.

```python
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
```

- [ ] **Step 5: 통과 확인**

Run: `.venv/bin/python scripts/build_hdmap_dataset.py --selfcheck`
Expected: `selfcheck OK`

- [ ] **Step 6: 실제 덤프로 파서 확인**

Run:

```bash
HD="/Volumes/Extreme SSD/Bamboos/AI_CCTV/인빅test/mapeye-hdmap-20261204b/HDMAP_INFO.sql.gz" \
.venv/bin/python - <<'EOF'
import gzip, itertools, json, os, sys
sys.path.insert(0, "scripts")
from build_hdmap_dataset import iter_rows, parse_mysql_geom, attach_z
with gzip.open(os.environ["HD"], "rt", encoding="utf-8", errors="replace") as f:
    rows = itertools.islice((r for r in iter_rows(f, "HDMAP_INFO") if r[10] == "B2_SURFACELINEMARK"), 3)
    for r in rows:
        xyz = attach_z(parse_mysql_geom(r[3]), json.loads(r[4]))
        print(len(r), r[0], r[10], json.loads(r[11]).get("kind"), xyz[0].shape, xyz[0][0].round(1))
EOF
```

Expected: 3줄. 각 줄은 `13 B2... B2_SURFACELINEMARK <kind> (n, 3) [x y z]` 형태이고, x는 약 20만~70만, y는 약 370만~430만, z는 0~1500 사이다. 예외가 나면 파서를 고친다.

- [ ] **Step 7: 커밋**

```bash
git add scripts/build_hdmap_dataset.py
git commit -m "feat: add SQL dump and geometry parsers for HD map dataset builder"
```

---

### Task 2: 카메라 투영과 래스터화

**Files:**
- Modify: `scripts/build_hdmap_dataset.py`

**Interfaces:**
- Consumes: 없음 (Task 1과 독립적인 순수 함수)
- Produces:
  - `Camera(fov, pitch, yaw, roll, x, y, z, w, h)` dataclass. 각도는 도 단위, `x,y,z`는 UTM, `w,h`는 preset 영상 크기.
    - `Camera.to_cam(xyz: (n,3)) -> (n,3)`: 카메라 공간. 깊이는 `-result[:, 2]`.
    - `Camera.to_px(pc: (n,3), out_w: int, out_h: int) -> (n,2)`: 출력 영상 크기 기준 픽셀.
  - `densify(xyz: (n,3), step: float = 2.0) -> (m,3)`
  - `draw_strip(mask, cam, xyz, half_w, value, max_range, near=1.0, min_px=1.0) -> None`
  - `draw_polygon(mask, cam, xyz, value, max_range, near=1.0) -> None`
  - `far_ignore(mask, cam, ground_z, max_range) -> None`
  - `h_error_px(cam, hjson: str | None, sample_xyz: (n,3)) -> float`: 계산할 수 없으면 `nan`.

- [ ] **Step 1: 실패하는 selfcheck 추가**

`selfcheck()` 안의 `print("selfcheck OK")` 바로 위에 추가한다.

```python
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
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/python scripts/build_hdmap_dataset.py --selfcheck`
Expected: `NameError: name 'Camera' is not defined`

- [ ] **Step 3: 구현**

`attach_z` 아래, `selfcheck()` 위에 추가한다.

```python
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
```

- [ ] **Step 4: 통과 확인**

Run: `.venv/bin/python scripts/build_hdmap_dataset.py --selfcheck`
Expected: `selfcheck OK`

- [ ] **Step 5: 커밋**

```bash
git add scripts/build_hdmap_dataset.py
git commit -m "feat: add mapeye-convention camera projection and mask rasterization"
```

---

### Task 3: HD맵 로드, 필터, 파이프라인, CLI

**Files:**
- Modify: `scripts/build_hdmap_dataset.py`

**Interfaces:**
- Consumes: Task 1의 `iter_rows`, `parse_mysql_geom`, `attach_z`. Task 2의 `Camera`, `densify`, `draw_strip`, `draw_polygon`, `far_ignore`, `h_error_px`.
- Produces:
  - `load_hdmap(dump: Path, cache: Path) -> dict`: `{"feats": [{"type", "kind", "id", "l", "r", "parts": [(n,3), ...]}], "bbox": (N,4) [minx, miny, maxx, maxy]}`
  - `load_cameras(tgz: Path) -> tuple[str, dict[str, tuple], list[dict]]`: (본부 이름, `cctvId → (utmX, utmY)`, preset 행 목록)
  - `render(cam: Camera, hd: dict, w: int, h: int, max_range: float) -> tuple[np.ndarray, np.ndarray, int]`: (마스크, 범위 안 링크 점 `(n,3)`, 선택된 피처 수)
  - `split_of(cctv_id: str) -> str`: `"train" | "val" | "test"`
  - `build_one(p: dict, meta_xy: tuple | None, hd: dict, a: argparse.Namespace) -> tuple[dict, bytes | None, np.ndarray | None, np.ndarray | None]`: (manifest 행, 프레임 원본 바이트, 디코드한 영상, 마스크)
  - CLI: `--db-dump`(1개 이상) `--hdmap-dump` `--out` `--limit` `--overwrite` `--road-pred-dir` `--max-range` `--max-cam-dist` `--max-h-err` `--min-road-frac` `--min-road-iou`

- [ ] **Step 1: 실패하는 selfcheck 추가**

`selfcheck()` 안의 `print("selfcheck OK")` 바로 위에 추가한다.

```python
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
```

- [ ] **Step 2: 실패 확인**

Run: `.venv/bin/python scripts/build_hdmap_dataset.py --selfcheck`
Expected: `NameError: name 'render' is not defined`

- [ ] **Step 3: 구현 (상수, 로더, render, 필터)**

`h_error_px` 아래, `selfcheck()` 위에 추가한다.

```python
# ── 클래스 매핑 ───────────────────────────────────────────────────────────
ROAD, LANE, CENTER_LINE, STOP_LINE, CROSSWALK = 1, 2, 3, 4, 5
B2_KIND_CLASS = {"503": LANE, "506": LANE, "501": CENTER_LINE, "530": STOP_LINE}
B2_WIDTH_M = {LANE: 0.15, CENTER_LINE: 0.15, STOP_LINE: 0.40}
CROSSWALK_KIND = "5321"
DEFAULT_HALF_LANE_M = 1.8
KEEP_TYPES = ("A2_LINK", "B2_SURFACELINEMARK", "B3_SURFACEMARK")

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
            if parts is None:
                skipped["no_z"] += 1
                continue
            feats.append({
                "type": typ, "kind": kind, "id": str(attr.get("id", row[0])),
                "l": attr.get("l_LinkId", ""), "r": attr.get("r_LinkId", ""), "parts": parts,
            })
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
```

- [ ] **Step 4: `main()` 교체**

기존 `main()` 함수 전체를 아래로 바꾼다.

```python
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
    hd = load_hdmap(a.hdmap_dump, a.out.parent / "hdmap_cache.pkl")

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
```

- [ ] **Step 5: 통과 확인**

Run: `.venv/bin/python scripts/build_hdmap_dataset.py --selfcheck`
Expected: `selfcheck OK`

selfcheck 6번의 `mask[470, 330] == 1`처럼 픽셀 위치를 짚은 assert가 실패하면, 실패한 마스크를 `cv2.imwrite`로 저장해 눈으로 보고 **구현이 틀렸는지 assert의 좌표가 틀렸는지** 먼저 가린다. 좌표를 고칠 때는 그 픽셀이 어느 지면 위치에 해당하는지 계산해 근거를 주석으로 남긴다.

- [ ] **Step 6: lint**

Run: `.venv/bin/ruff check scripts/build_hdmap_dataset.py`
Expected: `All checks passed!` (ruff가 `.venv`에 없으면 `uvx ruff check scripts/build_hdmap_dataset.py`)

- [ ] **Step 7: 커밋**

```bash
git add scripts/build_hdmap_dataset.py
git commit -m "feat: build HD map projected segmentation dataset from mapeye dumps"
```

---

### Task 4: 파일럿 20대와 육안 검수

이 작업은 사람이 결과를 보고 판단하는 관문이다. 검수 결과를 사용자에게 보고하고 승인받기 전에는 Task 5로 넘어가지 않는다.

**Files:**
- Modify: `scripts/build_hdmap_dataset.py` (검수 결과에 따라 상수·기본값만)
- Modify: `docs/superpowers/specs/2026-12-14-hdmap-projection-dataset-design.md` (확정한 값 기록)

**Interfaces:**
- Consumes: Task 3의 CLI
- Produces: `data/hdmap_proj_pilot/` (커밋하지 않음), 확정된 기본값

- [ ] **Step 1: 파일럿 실행**

```bash
DB="/Volumes/Extreme SSD/Bamboos/AI_CCTV/인빅test/db-old-20261208b/mapeye-db-busan-20261208_1744.tgz"
HD="/Volumes/Extreme SSD/Bamboos/AI_CCTV/인빅test/mapeye-hdmap-20261204b/HDMAP_INFO.sql.gz"
.venv/bin/python scripts/build_hdmap_dataset.py --db-dump "$DB" --hdmap-dump "$HD" \
    --out data/hdmap_proj_pilot --limit 20 --overwrite
```

Expected: 첫 실행은 HD맵 파싱 때문에 몇 분 걸리고 `HD맵 피처 ...개 로드` 줄이 나온다 (피처 수는 최대 약 38.6만 개: A2 13.8만 + B2 24.5만 + 횡단보도 약 2천에서 z가 없는 것을 뺀 수). 마지막에 `처리 20건, 통과 N건`과 사유별 건수가 나온다. 통과 수는 미리 알 수 없다.

- [ ] **Step 2: 산출물 형식 점검**

```bash
.venv/bin/python - <<'EOF'
import csv, glob
import cv2, numpy as np
from road_topology.segmentation.dataset import RoadTopologyDataset

masks = glob.glob("data/hdmap_proj_pilot/*/masks/*.png")
assert masks, "통과한 preset 이 없습니다"
for m in masks:
    a = cv2.imread(m, cv2.IMREAD_UNCHANGED)
    img = cv2.imread(m.replace("/masks/", "/images/").replace(".png", ".jpg"))
    assert a.ndim == 2 and a.shape == img.shape[:2], m
    assert set(np.unique(a).tolist()) <= {0, 1, 2, 3, 4, 5, 255}, m
for split in ("train", "val", "test"):
    ds = RoadTopologyDataset("data/hdmap_proj_pilot", split)
    if len(ds):
        s = ds[0]
        print(split, len(ds), tuple(s["image"].shape), tuple(s["mask"].shape), s["mask"].unique().tolist())
rows = list(csv.DictReader(open("data/hdmap_proj_pilot/manifest.csv", encoding="utf-8")))
for r in rows:
    print(r["ok"], r["stem"], r["reason"], "dist", r["cam_dist_m"], "h", r["cam_height_m"],
          "herr", r["h_err_px"], "road", r["road_frac"])
print("OK", len(masks), "masks")
EOF
```

Expected: split별 한 줄(이미지 `(3, H, W)`, 마스크 `(H, W)`), 20개 preset의 지표, 마지막에 `OK <n> masks`.

- [ ] **Step 3: 오버레이 육안 검수**

`data/hdmap_proj_pilot/overlays/pass/`와 `fail/`의 JPG를 전부 연다 (Read 도구로 이미지를 볼 수 있다). 색: 회색 road, 흰색 lane, 노란색 center_line, 빨간색 stop_line, 자홍색 crosswalk, 어두운 파란색 ignore.

각 장에 대해 아래를 기록한다.

| 확인 항목 | 판정 기준 |
|---|---|
| 차선 정합 | 그린 차선이 실제 차선 위에 있는가. 화면 아래쪽 기준으로 차선 폭 이내로 어긋나면 합격 |
| 도로 범위 | 회색이 실제 포장면과 맞는가. 갓길이 빠지는지, 중앙분리대를 덮는지 |
| 501 선의 위치 | 노란색이 중앙분리대 쪽 선인지, 차로 사이 선인지 |
| 원거리 | ignore 경계(300m)가 적절한가. 그 안쪽 먼 곳의 차선이 뭉개져 보이지 않는가 |
| 탈락 사유 | `fail/`의 사유가 눈으로 본 상태와 맞는가 |

증상별 조치:

| 증상 | 원인 후보 | 조치 |
|---|---|---|
| 모든 카메라에서 지도가 위나 아래로 일정하게 밀림 | 높이 기준 불일치. manifest의 `cam_height_m`가 5~40m를 벗어나는지 확인 | 사용자에게 보고하고 중단. 높이 보정 방식은 설계 변경이다 |
| 모든 카메라에서 좌우가 뒤집히거나 방향이 엉뚱함 | 투영 규약 오해 | `mapeye-calib/.../CameraProjectionUtils.java`와 `Camera`를 다시 대조. 사용자에게 보고 |
| 일부 카메라만 어긋남 | 그 preset의 캘리브 불량 | 지표(`cam_dist_m`, `h_err_px`)로 걸러지는지 확인하고 임계값 조정 |
| 회색이 갓길을 빼서 좁음 | road를 차로 폭으로만 그림 | 갓길 포함 여부를 사용자에게 묻는다 (`black_data` 라벨은 포장면 전체인지 함께 확인) |
| 노란색이 중앙선이 아님 | 501 해석 차이 | `B2_KIND_CLASS`에서 501을 `LANE`으로 바꿀지 사용자에게 묻는다 |
| 통과가 0~2건 | 필터가 과함, 또는 `no_meta_position` 다수 | 사유 분포를 보고 해당 임계값을 조정하거나 사용자에게 보고 |

- [ ] **Step 4: 검수 결과 보고와 승인**

사용자에게 다음을 보고한다: 통과/탈락 수와 사유 분포, 대표 오버레이 3~4장의 경로, 위 표의 항목별 판정, 바꾸려는 기본값과 근거. 갓길 포함 여부와 501 분류는 사용자 결정이므로 묻는다. 승인을 받은 뒤 다음 단계로 간다.

- [ ] **Step 5: 확정한 값 반영**

승인된 변경을 `scripts/build_hdmap_dataset.py`의 상수(`B2_KIND_CLASS`, `DEFAULT_HALF_LANE_M`, `road_half_width`의 clip 범위)와 `argparse` 기본값에 반영한다. 설계 문서 2절 "대조 결과"와 5절 필터 표의 초기값을 확정값으로 고치고, 8절에 파일럿에서 본 한계를 추가한다.

Run: `.venv/bin/python scripts/build_hdmap_dataset.py --selfcheck`
Expected: `selfcheck OK` (상수 변경으로 6번 assert가 깨지면, 바뀐 매핑에 맞게 기대값을 고친다)

- [ ] **Step 6: 커밋**

```bash
git add scripts/build_hdmap_dataset.py docs/superpowers/specs/2026-12-14-hdmap-projection-dataset-design.md
git commit -m "chore: tune HD map dataset defaults from 20-camera pilot"
```

---

### Task 5: 부산경남 전체 실행과 통과율 보고

**Files:**
- 없음 (산출물은 `data/hdmap_proj_v1/`, 커밋하지 않음)

**Interfaces:**
- Consumes: Task 4에서 확정한 기본값

- [ ] **Step 1: 전체 실행**

```bash
DB="/Volumes/Extreme SSD/Bamboos/AI_CCTV/인빅test/db-old-20261208b/mapeye-db-busan-20261208_1744.tgz"
HD="/Volumes/Extreme SSD/Bamboos/AI_CCTV/인빅test/mapeye-hdmap-20261204b/HDMAP_INFO.sql.gz"
.venv/bin/python scripts/build_hdmap_dataset.py --db-dump "$DB" --hdmap-dump "$HD" \
    --out data/hdmap_proj_v1
```

Expected: HD맵은 캐시에서 바로 로드된다. `처리 885건 안팎, 통과 N건`과 사유별 건수가 나온다. 10분을 넘기면 백그라운드로 돌린다.

- [ ] **Step 2: 형식 점검**

Task 4 Step 2의 점검 스크립트에서 `data/hdmap_proj_pilot`을 `data/hdmap_proj_v1`로 바꿔 실행한다 (preset별 출력 반복문은 빼도 된다).
Expected: `OK <n> masks`, split별 장수 출력.

- [ ] **Step 3: 무작위 50장 검수**

```bash
ls data/hdmap_proj_v1/overlays/pass | sort -R | head -50
```

나온 50장을 열어 "학습에 쓸 만함 / 아님"을 센다. 클래스별 픽셀 비율도 함께 낸다.

```bash
.venv/bin/python - <<'EOF'
import glob
import cv2, numpy as np
counts = np.zeros(256, np.int64)
for m in glob.glob("data/hdmap_proj_v1/*/masks/*.png"):
    counts += np.bincount(cv2.imread(m, cv2.IMREAD_UNCHANGED).ravel(), minlength=256)
names = ["background", "road", "lane", "center_line", "stop_line", "crosswalk"]
for i, n in enumerate(names):
    print(f"{n:12s} {counts[i] / counts.sum():.4%}")
print(f"{'ignore':12s} {counts[255] / counts.sum():.4%}")
EOF
```

- [ ] **Step 4: 보고**

사용자에게 보고한다: 처리 수, 통과 수와 통과율, 탈락 사유 분포, split별 장수, 클래스별 픽셀 비율(특히 crosswalk와 stop_line이 0에 가까운지), 50장 중 쓸 만한 비율, 눈에 띈 실패 유형. 다음 중 무엇을 할지 사용자가 정한다.

- 로컬의 나머지 본부 덤프를 `--db-dump`에 추가해 `--overwrite`로 다시 만들기
- 244 접속이 되면 최신 덤프로 다시 만들기
- 영상 필터(`--road-pred-dir`)나 차량 ignore 같은 보정 단계 추가 (별도 계획)
