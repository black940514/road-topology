#!/usr/bin/env python3
"""HD맵 투영 라벨 ↔ CVAT for images 1.1 (내보내기·가져오기).

면 클래스·zone·ignore 는 래스터 윤곽 → polygon, lane_marking·stop_line 은 투영한 선 → polyline.
클래스 이름/id/색은 build_hdmap_dataset.classes_info() 결과(classes)를 인자로 받는다.
"""
from __future__ import annotations

import csv
import io
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np

EPS_PX = 1.0       # approxPolyDP 허용 오차
MIN_AREA_PX = 20   # 이보다 작은 polygon 조각은 버린다
LINE_PX = {"lane_marking": 2, "stop_line": 3}  # polyline 이름 → 가져올 때 두께(px)
LINE_FILL_PX = 15  # 면 윤곽을 딸 때 선 밑으로 면을 넓히는 커널 크기
SPLITS = ("train", "val", "test")
REJECTED = "rejected"  # 자동 탈락했지만 투영은 된 이미지. 학습 split 이 아니다
FILES = (("images", ".jpg"), ("masks", ".png"), ("zones", ".png"))  # 이미지 한 장의 세 파일
TAGS = {"include": "#33cc33", "exclude": "#cc3333"}  # 이미지 태그: 학습셋 포함/제외를 CVAT 에서 정한다


def z_order(name, classes):
    """zone 이 아래, 차로 면, crosswalk, 선(stop_line 이 lane_marking 위), ignore 가 가장 위 (원본 render 순서)."""
    if name in {z["name"] for z in classes["zones"]}:
        return 0
    return {"crosswalk": 2, "lane_marking": 4, "stop_line": 5, "ignore": 6}.get(name, 1)


def cls_name(classes, cls_id):
    return next(c["name"] for c in classes["semantic"] if c["id"] == cls_id)


def labels_spec(classes):
    """labels.json: CVAT 작업을 만들 때 붙여 넣는 라벨 목록."""
    sem = [(c["name"], c["color"]) for c in classes["semantic"] if c["name"] != "background"]
    zon = [(z["name"], z["color"]) for z in classes["zones"]]
    return [{"name": n, "color": col, "type": "polyline" if n in LINE_PX else "polygon", "attributes": []}
            for n, col in sem + zon] + [{"name": n, "color": col, "type": "tag", "attributes": []}
                                         for n, col in TAGS.items()]


CUT_PX = 2  # 구멍을 바깥으로 여는 절개선 폭


def _slit(m, x, y, dx, dy):
    """(x,y) 에서 (dx,dy) 로 CUT_PX 폭 띠가 영역을 벗어날 때까지의 픽셀 [(rows, cols)]."""
    h, w = m.shape
    out = []
    while 0 <= x < w and 0 <= y < h:
        rows = slice(y, y + 1) if dy else slice(min(y, h - CUT_PX), min(y, h - CUT_PX) + CUT_PX)
        cols = slice(x, x + 1) if dx else slice(min(x, w - CUT_PX), min(x, w - CUT_PX) + CUT_PX)
        if not m[rows, cols].any():
            break
        out.append((rows, cols))
        x, y = x + dx, y + dy
    return out


def cut_holes(binary):
    """구멍마다 영역 밖(또는 다른 구멍)까지 CUT_PX 폭 절개선을 내 구멍 없는 모양으로 만든다.
    CVAT polygon 은 구멍이 없어서, 바깥 윤곽만 내보내면 가져올 때 구멍이 메워진다.
    절개선은 구멍의 위·아래·왼·오른쪽 끝점에서 그 방향으로 낸 것 중 가장 짧은 것 (지워지는 픽셀이 적고,
    차로 사이 선 밑처럼 다른 도형이 다시 덮는 자리일 때가 많다). 구멍끼리 이어지면 다음 바퀴에서 다시 연다."""
    m = binary.astype(np.uint8)
    while True:
        contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        holes = [c.reshape(-1, 2) for c, hh in zip(contours, hier[0])
                 if hh[3] >= 0] if hier is not None else []
        if not holes:
            return m
        for c in holes:
            slits = []
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                d = c @ np.array([dx, dy])
                # 끝점은 안쪽 바로 옆이 구멍인 점 (대각선으로만 닿은 점이면 절개선이 구멍에 안 닿는다)
                ok = [(x, y) for x, y in c[d == d.max()] if m[y - dy, x - dx] == 0]
                slits.append(_slit(m, *ok[0], dx, dy))
            for rows, cols in min(slits, key=len):
                m[rows, cols] = 0


def raster_polygons(binary):
    """bool 래스터 → 단순화한 외곽 polygon 목록. 구멍은 cut_holes 의 절개선으로 바깥 윤곽에 포함한다."""
    contours, _ = cv2.findContours(cut_holes(binary), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        q = cv2.approxPolyDP(c, EPS_PX, True).reshape(-1, 2)
        if len(q) >= 3 and cv2.contourArea(q) >= MIN_AREA_PX:
            out.append(q.astype(float))
    return out


def _clip_seg(p, q, xmax, ymax):
    """선분 p-q 를 [0,xmax]×[0,ymax] 로 자른다 (Liang–Barsky). 밖이면 None."""
    t0, t1, d = 0.0, 1.0, q - p
    for pk, qk in ((-d[0], p[0]), (d[0], xmax - p[0]), (-d[1], p[1]), (d[1], ymax - p[1])):
        if pk == 0:
            if qk < 0:
                return None
        elif pk < 0:
            t0 = max(t0, qk / pk)
        else:
            t1 = min(t1, qk / pk)
    return None if t0 > t1 else (p + t0 * d, p + t1 * d)


def clip_polyline(uv, w, h):
    """화면 좌표 선을 화면 사각형으로 잘라 이어진 조각 목록으로 낸다."""
    out, cur = [], None
    for a, b in zip(uv[:-1], uv[1:]):
        s = _clip_seg(a, b, w - 1, h - 1)
        if s is not None and cur is not None and np.allclose(cur[-1], s[0]):
            cur.append(s[1])
            continue
        if cur is not None:
            out.append(np.array(cur))
        cur = None if s is None else [s[0], s[1]]
    if cur is not None:
        out.append(np.array(cur))
    return [c for c in out if np.hypot(*np.diff(c, axis=0).T).sum() >= 1.0]


def mask_shapes(semantic, zones, lines, classes, lane_no=None):
    """semantic/zone 래스터와 투영한 선 → [(label, "polygon"|"polyline", (n,2) 점, z_order)].

    lane_no (차로 번호 래스터)를 주면 같은 클래스 안에서도 차로 번호별로 polygon 을 따로 낸다 (lane3plus 의 3·4·5차로)."""
    h, w = semantic.shape
    line_ids = [c["id"] for c in classes["semantic"] if c["name"] in LINE_PX]
    under_line = np.isin(semantic, line_ids)
    kernel = np.ones((LINE_FILL_PX, LINE_FILL_PX), np.uint8)
    shapes = []
    for z in classes["zones"]:
        shapes += [(z["name"], "polygon", q, 0) for q in raster_polygons((zones & z["bit"]) > 0)]
    for c in classes["semantic"]:
        if c["name"] == "background" or c["name"] in LINE_PX:
            continue
        whole = semantic == c["id"]
        split = lane_no is not None and c["name"].startswith(("approach_", "recede_"))
        for m in [whole & (lane_no == n) for n in np.unique(lane_no[whole])] if split else [whole]:
            if c["name"] != "ignore" and m.any():
                # 선이 덮은 자리까지 면을 넓힌다. 안 그러면 가져올 때(선 2~3 px) 굵은 선 자리가 배경 틈으로 남는다.
                # ponytail: LINE_FILL_PX/2 보다 굵은 선(카메라 바로 앞)은 일부 틈이 남을 수 있다
                m |= (cv2.dilate(m.astype(np.uint8), kernel) > 0) & under_line
            shapes += [(c["name"], "polygon", q, z_order(c["name"], classes)) for q in raster_polygons(m)]
    for cls, uv in lines:
        name = cls_name(classes, cls)
        for run in clip_polyline(np.asarray(uv, float), w, h):
            q = cv2.approxPolyDP(run.astype(np.float32).reshape(-1, 1, 2), EPS_PX, False).reshape(-1, 2)
            if len(q) >= 2:
                shapes.append((name, "polyline", q.astype(float), z_order(name, classes)))
    return shapes


def write_xml(path, items):
    """items: [(image name, w, h, shapes)] → CVAT for images 1.1 XML (이미지는 name 으로 매칭).
    kind 가 "tag" 인 항목은 <tag label=.../> 로 쓴다 (빌드할 때는 태그를 붙이지 않는다)."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    for i, (name, w, h, shapes) in enumerate(items):
        im = ET.SubElement(root, "image", id=str(i), name=name, width=str(w), height=str(h))
        for label, kind, pts, z in shapes:
            if kind == "tag":
                ET.SubElement(im, "tag", label=label, source="manual")
                continue
            ET.SubElement(im, kind, label=label, occluded="0", source="manual", z_order=str(z),
                          points=";".join(f"{x:.2f},{y:.2f}" for x, y in pts))
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def read_xml(src):
    """annotations.xml 또는 CVAT export zip → [(image name, w, h, shapes)]. 모든 도형을 담는다 (_shape_data).
    이미지 태그는 (label, "tag", None, z) 로 shapes 에 들어간다."""
    src = Path(src)
    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as zf:
            root = ET.parse(io.BytesIO(zf.read(next(n for n in zf.namelist() if n.endswith(".xml"))))).getroot()
    else:
        root = ET.parse(src).getroot()
    items = []
    for im in root.iter("image"):
        shapes = [(el.get("label"), el.tag, _shape_data(el), int(el.get("z_order") or 0)) for el in im]
        items.append((im.get("name"), int(im.get("width")), int(im.get("height")), shapes))
    return items


def _shape_data(el):
    """polygon/polyline → (n,2) 점, mask → (left, top, bool 크롭), 그 밖의 도형 → None (rasterize 가 세어 경고)."""
    if el.tag in ("polygon", "polyline"):
        return np.array([p.split(",") for p in el.get("points").split(";")], float)
    if el.tag == "mask":  # CVAT 브러시: bbox 크롭을 행 우선으로 펼쳐 0-run 부터 번갈아 적은 run 길이
        left, top, bw, bh = (int(el.get(k)) for k in ("left", "top", "width", "height"))
        rle = [int(v) for v in el.get("rle").split(",")]
        return left, top, np.repeat(np.arange(len(rle)) % 2, rle).reshape(bh, bw).astype(bool)
    return None


def rasterize(shapes, w, h, classes):
    """도형 → (semantic 마스크, zone 비트마스크, 모르는 도형 Counter). semantic 은 z_order 순으로 덮고,
    ignore 는 XML z_order 와 상관없이 마지막에 덮는다 (원본 render 에서 far_ignore 가 선 위를 덮는 것과 같게)."""
    sem_id = {c["name"]: c["id"] for c in classes["semantic"]}
    zone_bit = {z["name"]: z["bit"] for z in classes["zones"]}
    semantic, zones, skipped = np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8), Counter()
    for label, kind, pts, _ in sorted(shapes, key=lambda s: (s[0] == "ignore", s[3])):
        if kind == "tag" and label in TAGS:
            continue  # 이미지 태그는 그리지 않는다 (import_cvat 이 포함/제외에 쓴다)
        if kind == "mask" and (label in zone_bit or label in sem_id and label != "background"):
            left, top, crop = pts
            layer = np.zeros((h, w), bool)
            layer[top:top + crop.shape[0], left:left + crop.shape[1]] = crop[:h - top, :w - left]
            if label in zone_bit:
                zones[layer] |= zone_bit[label]
            else:
                semantic[layer] = sem_id[label]
            continue
        if kind not in ("polygon", "polyline"):
            skipped[f"{kind}:{label}"] += 1
            continue
        p = [np.round(pts).astype(np.int32)]
        if label in zone_bit and kind == "polygon":
            layer = np.zeros((h, w), np.uint8)
            cv2.fillPoly(layer, p, 1)
            zones[layer > 0] |= zone_bit[label]
        elif label in sem_id and label != "background" and kind == "polygon":
            cv2.fillPoly(semantic, p, sem_id[label])
        elif label in LINE_PX and kind == "polyline":
            cv2.polylines(semantic, p, False, sem_id[label], LINE_PX[label])
        else:
            skipped[f"{kind}:{label}"] += 1
    return semantic, zones, skipped


def _imwrite(path, arr):
    """cv2.imwrite 는 실패해도 False 만 돌려주므로 예외로 바꾼다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        ok = cv2.imwrite(str(path), arr)
    except cv2.error as e:
        raise OSError(f"쓰기 실패: {path}: {e}") from e
    if not ok:
        raise OSError(f"쓰기 실패: {path}")


def import_cvat(src, out, classes, overlay):
    """검수한 XML/zip 의 이미지만 masks, zones 와 overlays 를 다시 쓴다. 반환: 다시 쓴 장 수.

    이미지는 out/<split> 와 out/rejected 에서 찾는다. 태그 규칙:
      exclude → split 에 있던 이미지는 rejected 로 옮긴다. include → rejected 에 있던 이미지는
      manifest.csv 의 split 으로 옮긴다. 태그 없음 → 있던 자리에 반영. 두 태그가 함께 있으면 건너뛴다.
    지원하지 않는 도형이나 모르는 라벨이 하나라도 든 이미지는 아무것도 쓰지 않고 건너뛴다 (끝에 이름·사유 출력).
    도형이 없는 이미지는 빈 마스크로 반영한다. 세 파일을 다 쓴 이미지만 cvat_imported.txt 에 남기고,
    옮긴 이미지는 cvat_moved.csv(stem,from,to) 에 누적한다. manifest.csv 는 고쳐 쓰지 않는다.
    """
    out, done, missing, rejected, conflict, moved = Path(out), [], [], [], [], []
    log = out / "cvat_imported.txt"  # 검수 반영한 이미지 기록
    split_of = {}
    if (out / "manifest.csv").exists():
        with (out / "manifest.csv").open(newline="", encoding="utf-8") as f:
            split_of = {r["stem"]: r["split"] for r in csv.DictReader(f)}
    try:
        for name, w, h, shapes in read_xml(src):
            stem = Path(name).stem
            loc = next((d for d in (*SPLITS, REJECTED) if (out / d / "images" / f"{stem}.jpg").exists()), None)
            img = cv2.imread(str(out / loc / "images" / f"{stem}.jpg")) if loc else None
            if img is None or img.shape[:2] != (h, w):
                missing.append(name)
                continue
            tags = {s[0] for s in shapes if s[1] == "tag"}
            if TAGS.keys() <= tags:
                conflict.append(name)
                continue
            semantic, zones, sk = rasterize(shapes, w, h, classes)
            if sk:
                rejected.append((name, dict(sk)))
                continue
            dest = loc
            if "exclude" in tags:
                dest = REJECTED
            elif "include" in tags and loc == REJECTED:
                dest = split_of.get(stem)
                if dest not in SPLITS:
                    missing.append(f"{name}(manifest split 없음)")
                    continue
            new = [out / dest / sub / f"{stem}{ext}" for sub, ext in FILES]
            verdict = "fail" if dest == REJECTED else "pass"
            try:
                if dest != loc:
                    new[0].parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(out / loc / "images" / f"{stem}.jpg", new[0])
                _imwrite(new[1], semantic)
                _imwrite(new[2], zones)
                _imwrite(out / "overlays" / verdict / f"{stem}.jpg", overlay(img, semantic, zones))
            except Exception:
                if dest != loc:  # 옮기다 실패하면 새 자리에 쓴 것을 지워 원래 자리만 남긴다
                    for path in new:
                        path.unlink(missing_ok=True)
                raise
            if dest != loc:
                for sub, ext in FILES:
                    (out / loc / sub / f"{stem}{ext}").unlink(missing_ok=True)
                (out / "overlays" / ("pass" if verdict == "fail" else "fail") / f"{stem}.jpg").unlink(missing_ok=True)
                moved.append((stem, loc, dest))
            done.append(stem)
    finally:  # 중간에 예외가 나도 끝까지 쓴 이미지는 기록한다
        if done:
            old = log.read_text().split() if log.exists() else []
            log.write_text("".join(f"{s}\n" for s in sorted(set(old) | set(done))))
        if moved:
            mlog = out / "cvat_moved.csv"
            head = not mlog.exists()
            with mlog.open("a", newline="", encoding="utf-8") as f:
                cw = csv.writer(f)
                if head:
                    cw.writerow(("stem", "from", "to"))
                cw.writerows(moved)
    n = len(done)
    print(f"CVAT {n}장 반영 → {out}"
          + (f", 데이터셋에 없거나 크기가 다른 이미지 {len(missing)}장: {missing[:5]}" if missing else ""))
    print(f"포함 {sum(t != REJECTED for _, _, t in moved)}장, 제외 {sum(t == REJECTED for _, _, t in moved)}장")
    if conflict:
        print(f"건너뜀 {len(conflict)}장 (include 와 exclude 태그가 함께 있음). 기존 파일은 그대로: {conflict}")
    if rejected:
        print(f"건너뜀 {len(rejected)}장 (지원하지 않는 도형 또는 모르는 라벨, 종류:라벨 → 개수). 기존 파일은 그대로:")
        for name, why in rejected:
            print(f"  {name}: {why}")
    return n


def selfcheck(classes, overlay) -> None:
    sem_id = {c["name"]: c["id"] for c in classes["semantic"]}
    zone_bit = {z["name"]: z["bit"] for z in classes["zones"]}
    w, h = 320, 240

    # 합성 semantic: 차로 면 2개, 횡단보도, ignore, 버릴 작은 조각
    sem = np.zeros((h, w), np.uint8)
    sem[150:240, 20:150] = sem_id["approach_lane1"]
    sem[150:240, 150:300] = sem_id["recede_lane1"]
    cv2.fillPoly(sem, [np.array([[100, 149], [220, 149], [180, 110], [140, 110]], np.int32)], sem_id["road_unknown"])
    sem[180:200, 60:260] = sem_id["crosswalk"]
    sem[60:100, :] = sem_id["ignore"]
    sem[20:23, 20:23] = sem_id["approach_lane2"]  # 9 px² < 20 → 버림
    zones = np.zeros((h, w), np.uint8)
    zones[140:240, 10:310] |= zone_bit["detection_area"]
    zones[170:240, 30:140] |= zone_bit["signal_wait"]
    cv2.fillPoly(zones, [np.array([[200, 239], [300, 239], [300, 150]], np.int32)], zone_bit["merge"])
    zones[200:240, 150:250] |= zone_bit["diverge"]
    # 투영한 선 (화면 밖으로 나가는 선 포함)
    lines = [
        (sem_id["lane_marking"], np.array([[150.0, 260], [150, 200], [150, 120]])),
        (sem_id["lane_marking"], np.array([[-50.0, 230], [400, 130]])),
        (sem_id["stop_line"], np.array([[20.0, 210], [150, 210]])),
        (sem_id["lane_marking"], np.array([[-50.0, -10], [-20, -30]])),  # 전부 화면 밖 → 없음
    ]
    for cls, uv in lines:  # 실제 render 처럼 선이 면 위를 덮는다
        cv2.polylines(sem, [np.round(uv).astype(np.int32)], False, cls, LINE_PX[cls_name(classes, cls)])

    shapes = mask_shapes(sem, zones, lines, classes)
    spec = labels_spec(classes)
    spec_type = {s["name"]: s["type"] for s in spec}
    assert set(spec_type) == ({c["name"] for c in classes["semantic"] if c["name"] != "background"}
                              | set(zone_bit) | set(TAGS))
    assert spec_type["include"] == spec_type["exclude"] == "tag"  # (f) tag 타입 라벨 2개
    assert spec_type["lane_marking"] == spec_type["stop_line"] == "polyline" and spec_type["ignore"] == "polygon"
    assert all(s["color"].startswith("#") and len(s["color"]) == 7 and s["attributes"] == [] for s in spec)
    labels = {s[0] for s in shapes}
    assert "approach_lane2" not in labels, "20 px² 미만 조각은 버린다"
    assert {"approach_lane1", "recede_lane1", "road_unknown", "crosswalk", "ignore", "lane_marking", "stop_line",
            *zone_bit} <= labels, labels
    z = {s[0]: s[3] for s in shapes}
    assert max(z[n] for n in zone_bit) < z["approach_lane1"] < z["crosswalk"] < min(z["lane_marking"], z["stop_line"])
    assert all(z["ignore"] > z[n] for n in ("lane_marking", "stop_line"))  # ignore 가 선 위 (v2-fix-2)
    for label, kind, pts, _ in shapes:
        if kind == "polyline":
            assert ((pts >= 0) & (pts <= [w - 1, h - 1])).all(), pts  # 화면 안으로 잘림
    assert sum(s[0] == "lane_marking" for s in shapes) == 2

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        xml = tmp / "annotations.xml"
        write_xml(xml, [("a.jpg", w, h, shapes), ("missing.jpg", w, h, shapes)])
        # 태그: 면은 polygon, 선은 polyline. 모든 label 이 labels.json 에 있다
        root = ET.parse(xml).getroot()
        assert root.find("version").text == "1.1"
        els = [el for im in root.iter("image") for el in im]
        assert els and all(el.get("label") in spec_type and el.tag == spec_type[el.get("label")] for el in els)
        assert all(el.get("occluded") == "0" and el.get("source") == "manual" for el in els)
        with zipfile.ZipFile(tmp / "export.zip", "w") as zf:  # CVAT export zip
            zf.write(xml, "annotations.xml")
        items = read_xml(xml)
        assert [(n, iw, ih) for n, iw, ih, _ in items] == [("a.jpg", w, h), ("missing.jpg", w, h)]
        assert [s[:2] for s in read_xml(tmp / "export.zip")[0][3]] == [s[:2] for s in items[0][3]]

        sem2, zones2, skipped = rasterize(items[0][3], w, h, classes)
        assert not skipped
        for name in ("approach_lane1", "recede_lane1", "road_unknown", "crosswalk", "ignore"):
            a, b = sem == sem_id[name], sem2 == sem_id[name]
            iou = (a & b).sum() / (a | b).sum()
            assert iou >= 0.95, (name, iou)
        for name, bit in zone_bit.items():
            a, b = (zones & bit) > 0, (zones2 & bit) > 0
            iou = (a & b).sum() / (a | b).sum()
            assert iou >= 0.95, (name, iou)
        assert (sem2 == sem_id["lane_marking"]).sum() > 0 and (sem2 == sem_id["stop_line"]).sum() > 0
        # 선 아래 틈이 배경으로 남지 않는다 (차로 면이 선 밑까지 이어짐)
        assert (sem2[152:240, 140:160] != 0).all() and (sem2[205:216, 22:148] != 0).all()
        _, _, sk = rasterize([("unknown_label", "polygon", np.array([[0.0, 0], [9, 0], [9, 9]]), 0)], w, h, classes)
        assert sk == Counter({"polygon:unknown_label": 1})

        # --import-cvat: XML 에 있는 이미지의 masks/zones/overlays 만 다시 쓴다
        ds = tmp / "ds"
        for d in ("images", "masks", "zones"):
            (ds / "val" / d).mkdir(parents=True)
        cv2.imwrite(str(ds / "val" / "images" / "a.jpg"), np.full((h, w, 3), 90, np.uint8))
        cv2.imwrite(str(ds / "val" / "masks" / "a.png"), np.zeros((h, w), np.uint8))
        cv2.imwrite(str(ds / "val" / "zones" / "a.png"), np.zeros((h, w), np.uint8))
        assert import_cvat(tmp / "export.zip", ds, classes, overlay) == 1  # missing.jpg 는 데이터셋에 없음
        m = cv2.imread(str(ds / "val" / "masks" / "a.png"), cv2.IMREAD_GRAYSCALE)
        zz = cv2.imread(str(ds / "val" / "zones" / "a.png"), cv2.IMREAD_GRAYSCALE)
        assert (m == sem2).all() and (zz == zones2).all()
        assert (ds / "overlays" / "pass" / "a.jpg").exists()
        # 반영한 stem 을 cvat_imported.txt 에 합쳐서(중복 없이 정렬) 남긴다
        (ds / "cvat_imported.txt").write_text("zz\n")
        assert import_cvat(xml, ds, classes, overlay) == 1
        assert import_cvat(xml, ds, classes, overlay) == 1
        assert (ds / "cvat_imported.txt").read_text().split() == ["a", "zz"]

        # <mask>(CVAT 브러시)는 칠하고, <box> 는 건너뛴 수로 보고한다
        crop = np.zeros((10, 20), bool)
        crop[2:8, 5:15] = True
        flat = crop.ravel().astype(np.int8)
        edges = np.flatnonzero(np.diff(flat)) + 1
        rle = np.diff(np.r_[0, edges, flat.size]).tolist()  # 0-run 부터 (첫 값이 False 라서)
        (tmp / "brush.xml").write_text(
            f'<annotations><image id="0" name="a.jpg" width="{w}" height="{h}">'
            f'<mask label="approach_lane1" source="manual" occluded="0" z_order="0" '
            f'rle="{", ".join(map(str, rle))}" left="30" top="40" width="20" height="10"/>'
            f'<mask label="detection_area" source="manual" occluded="0" z_order="0" '
            f'rle="{", ".join(map(str, rle))}" left="100" top="100" width="20" height="10"/>'
            f'<box label="approach_lane1" xtl="1" ytl="1" xbr="5" ybr="5" z_order="0"/>'
            f'</image></annotations>')
        (bitem,) = read_xml(tmp / "brush.xml")
        bsem, bzones, bsk = rasterize(bitem[3], w, h, classes)
        exp = np.zeros((h, w), bool)
        exp[40:50, 30:50] = crop
        assert ((bsem == sem_id["approach_lane1"]) == exp).all()
        expz = np.zeros((h, w), bool)
        expz[100:110, 100:120] = crop
        assert (((bzones & zone_bit["detection_area"]) > 0) == expz).all()
        assert bsk == Counter({"box:approach_lane1": 1}), bsk

        # 가져오기 안전성: 지원하지 않는 도형·모르는 라벨이 든 이미지는 건너뛴다 (기존 파일 그대로, 기록 안 함)
        val = ds / "val"
        before = {sub: (val / sub / "a.png").read_bytes() for sub in ("masks", "zones")}
        ov_before = (ds / "overlays" / "pass" / "a.jpg").read_bytes()
        (ds / "cvat_imported.txt").write_text("zz\n")
        for bad in ('<box label="approach_lane1" xtl="1" ytl="1" xbr="5" ybr="5" z_order="0"/>',
                    '<polygon label="no_such_label" points="0,0;9,0;9,9" z_order="0"/>'):
            (tmp / "bad.xml").write_text(f'<annotations><image id="0" name="a.jpg" width="{w}" height="{h}">'
                                         f'<polygon label="approach_lane1" points="0,0;90,0;90,90" z_order="0"/>'
                                         f'{bad}</image></annotations>')
            assert import_cvat(tmp / "bad.xml", ds, classes, overlay) == 0, bad
            assert {sub: (val / sub / "a.png").read_bytes() for sub in ("masks", "zones")} == before
            assert (ds / "overlays" / "pass" / "a.jpg").read_bytes() == ov_before
            assert (ds / "cvat_imported.txt").read_text().split() == ["zz"]
        # 도형이 하나도 없는 <image> (검수자가 다 지움) 는 빈 마스크로 반영한다
        (tmp / "empty.xml").write_text(f'<annotations><image id="0" name="a.jpg" width="{w}" height="{h}">'
                                       f'</image></annotations>')
        assert import_cvat(tmp / "empty.xml", ds, classes, overlay) == 1
        for sub in ("masks", "zones"):
            assert not cv2.imread(str(val / sub / "a.png"), cv2.IMREAD_GRAYSCALE).any(), sub
        assert (ds / "cvat_imported.txt").read_text().split() == ["a", "zz"]
        # 세 파일 중 하나라도 못 쓰면 예외로 드러나고 기록에 넣지 않는다
        (ds / "cvat_imported.txt").write_text("zz\n")
        (ds / "overlays" / "pass" / "a.jpg").unlink()
        (ds / "overlays" / "pass" / "a.jpg").mkdir()  # 파일 자리에 폴더 → overlay 쓰기 실패
        try:
            import_cvat(xml, ds, classes, overlay)
            raise AssertionError("쓰기 실패는 예외여야 함")
        except OSError:
            pass
        assert (ds / "cvat_imported.txt").read_text().split() == ["zz"]

        # (f) 태그는 write_xml → read_xml 왕복에서 보존되고, 그리지 않으며 건너뛸 사유도 아니다
        tagged = shapes + [("include", "tag", None, 0)]
        write_xml(tmp / "tag.xml", [("t.jpg", w, h, tagged)])
        assert [el.get("label") for el in ET.parse(tmp / "tag.xml").getroot().find("image").iter("tag")] == ["include"]
        titems = read_xml(tmp / "tag.xml")[0][3]
        assert [s[:2] for s in titems] == [s[:2] for s in tagged]
        tsem, tzones, tsk = rasterize(titems, w, h, classes)
        assert not tsk and (tsem == sem2).all() and (tzones == zones2).all()
        assert rasterize([("bogus", "tag", None, 0)], w, h, classes)[2] == Counter({"tag:bogus": 1})

        # (b)~(e) 태그에 따른 split ↔ rejected 이동
        d2 = tmp / "ds2"
        place = {"r": REJECTED, "e": "val", "k": REJECTED, "c": REJECTED}
        for stem, where in place.items():
            for sub in ("images", "masks", "zones"):
                (d2 / where / sub).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d2 / where / "images" / f"{stem}.jpg"), np.full((h, w, 3), 90, np.uint8))
            cv2.imwrite(str(d2 / where / "masks" / f"{stem}.png"), np.zeros((h, w), np.uint8))
            cv2.imwrite(str(d2 / where / "zones" / f"{stem}.png"), np.zeros((h, w), np.uint8))
        for verdict, stem in (("fail", "r"), ("pass", "e")):
            (d2 / "overlays" / verdict).mkdir(parents=True, exist_ok=True)
            (d2 / "overlays" / verdict / f"{stem}.jpg").write_bytes(b"old")
        (d2 / "manifest.csv").write_text("stem,split,ok\nr,train,0\ne,val,1\nk,test,0\nc,train,0\n")
        c_before = {sub: (d2 / REJECTED / sub / f"c{ext}").read_bytes() for sub, ext in FILES}
        tag = {"r": ["include"], "e": ["exclude"], "k": [], "c": ["include", "exclude"]}
        write_xml(tmp / "move.xml", [(f"{s}.jpg", w, h, shapes + [(t, "tag", None, 0) for t in tag[s]]) for s in tag])
        assert import_cvat(tmp / "move.xml", d2, classes, overlay) == 3

        def where_is(stem):
            return [d for d in (*SPLITS, REJECTED) for sub, ext in FILES if (d2 / d / sub / f"{stem}{ext}").exists()]
        # (b) include: rejected → manifest 의 split(train), 마스크는 XML 대로
        assert where_is("r") == ["train"] * 3
        assert (cv2.imread(str(d2 / "train" / "masks" / "r.png"), cv2.IMREAD_GRAYSCALE) == sem2).all()
        assert (cv2.imread(str(d2 / "train" / "zones" / "r.png"), cv2.IMREAD_GRAYSCALE) == zones2).all()
        assert (d2 / "overlays" / "pass" / "r.jpg").exists() and not (d2 / "overlays" / "fail" / "r.jpg").exists()
        # (c) exclude: split → rejected
        assert where_is("e") == [REJECTED] * 3
        assert (cv2.imread(str(d2 / REJECTED / "masks" / "e.png"), cv2.IMREAD_GRAYSCALE) == sem2).all()
        assert (d2 / "overlays" / "fail" / "e.jpg").exists() and not (d2 / "overlays" / "pass" / "e.jpg").exists()
        # (d) 태그 없는 rejected 는 rejected 에 남고 도형만 반영
        assert where_is("k") == [REJECTED] * 3
        assert (cv2.imread(str(d2 / REJECTED / "masks" / "k.png"), cv2.IMREAD_GRAYSCALE) == sem2).all()
        assert (d2 / "overlays" / "fail" / "k.jpg").exists() and not (d2 / "overlays" / "pass" / "k.jpg").exists()
        # (e) include+exclude → 건너뜀, 파일 그대로, 기록 안 함
        assert where_is("c") == [REJECTED] * 3
        assert {sub: (d2 / REJECTED / sub / f"c{ext}").read_bytes() for sub, ext in FILES} == c_before
        assert (d2 / "cvat_imported.txt").read_text().split() == ["e", "k", "r"]
        moved_rows = (d2 / "cvat_moved.csv").read_text().splitlines()
        assert moved_rows == ["stem,from,to", "r,rejected,train", "e,val,rejected"], moved_rows
        # 다시 가져오면 이미 옮긴 자리에서 반영만 하고, cvat_moved.csv 에 더 쌓이지 않는다
        assert import_cvat(tmp / "move.xml", d2, classes, overlay) == 3
        assert where_is("r") == ["train"] * 3 and where_is("e") == [REJECTED] * 3
        assert (d2 / "cvat_moved.csv").read_text().splitlines() == moved_rows
        # include 인데 manifest 에 split 이 없으면 옮기지 않는다
        (d2 / "manifest.csv").write_text("stem,split,ok\n")
        write_xml(tmp / "k.xml", [("k.jpg", w, h, [("include", "tag", None, 0)])])
        assert import_cvat(tmp / "k.xml", d2, classes, overlay) == 0 and where_is("k") == [REJECTED] * 3

    # 가져올 때 ignore 는 선 위에 덮는다 (원본 render 와 같은 우선순위), XML z_order 와 무관
    ign_sq = np.array([[100.0, 100], [200, 100], [200, 200], [100, 200]])
    for zi, zl in ((3, 4), (9, 0)):
        isem, _, _ = rasterize([("ignore", "polygon", ign_sq, zi),
                                ("lane_marking", "polyline", np.array([[50.0, 150], [250, 150]]), zl),
                                ("stop_line", "polyline", np.array([[150.0, 50], [150, 230]]), zl + 1)], w, h, classes)
        assert (isem[100:201, 100:201] == sem_id["ignore"]).all() and (isem == sem_id["lane_marking"]).any()

    # 절개선은 구멍을 반드시 연다: 대각선으로만 닿는 윤곽점, 이어진 구멍 여러 개, 화면 가장자리 구멍
    for holes_at in ([(5, 5)], [(5, 5), (6, 6)], [(3, 3), (3, 8), (8, 3), (8, 8), (5, 6)], [(1, 10)]):
        t = np.ones((12, 12), np.uint8)
        for y, x in holes_at:
            t[y, x] = 0
        cut = cut_holes(t)
        _, hier = cv2.findContours(cut, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        assert (hier[0][:, 3] < 0).all() and cut.sum() >= t.sum() - 2 * 6 * len(holes_at), holes_at

    # 구멍이 있는 면(고리 모양 차로, 가운데가 빈 detection_area)은 왕복 뒤에도 구멍이 남는다
    yy, xx = np.mgrid[:h, :w]
    ring = (np.hypot(xx - 160, yy - 120) < 100) & (np.hypot(xx - 160, yy - 120) >= 40)
    hole = np.hypot(xx - 160, yy - 120) < 38
    hsem = np.where(ring, sem_id["approach_lane1"], 0).astype(np.uint8)
    hzones = np.zeros((h, w), np.uint8)
    hzones[20:220, 20:300] = zone_bit["detection_area"]
    hzones[80:160, 120:200] = 0
    hsem[200:210, 0:w] = sem_id["ignore"]
    hsem[203:207, 100:140] = 0  # ignore 안의 구멍
    for label, kind, pts, _ in mask_shapes(hsem, hzones, [], classes):
        assert kind == "polygon"
    hsem2, hzones2, _ = rasterize(mask_shapes(hsem, hzones, [], classes), w, h, classes)
    for a, b, inner in ((hsem == sem_id["approach_lane1"], hsem2 == sem_id["approach_lane1"], hole),
                        ((hzones & zone_bit["detection_area"]) > 0, (hzones2 & zone_bit["detection_area"]) > 0,
                         np.pad(np.ones((76, 76), bool), ((82, h - 158), (122, w - 198)))),
                        (hsem == sem_id["ignore"], hsem2 == sem_id["ignore"],
                         np.pad(np.ones((2, 36), bool), ((204, h - 206), (102, w - 138))))):
        kept = (~b[inner]).mean()
        iou = (a & b).sum() / (a | b).sum()
        assert kept >= 0.95 and iou >= 0.95, (kept, iou)
    print("hdmap_cvat selfcheck OK")
