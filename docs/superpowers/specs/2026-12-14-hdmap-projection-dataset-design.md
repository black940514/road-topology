# HD맵 투영 기반 segmentation 학습데이터 설계

- 작성일: 2026-12-14
- 상태: 사용자 검토 대기

## 1. 목표

244서버 mapeye DB의 CCTV 캘리브레이션 결과와 정밀도로지도(HD맵)를 이용해, 사람이 라벨링하지 않고 다중 클래스 segmentation 학습데이터를 만든다.

- 학습데이터: 244 고속도로 CCTV (AI CCTV 전환사업, 약 4천 대 규모)
- 최종 모델 용도: 고속도로와 국도를 함께 다루는 범용 CCTV 모델
- 국도 현재 데이터(`data/cctv_human_gt90_flat` 등)는 **road 평가 전용**으로 남긴다
- 국도 HD맵 데이터는 나중에 전달받아 같은 파이프라인에 넣는다

### 비목표

- 국도 이미지에 lane·crosswalk 라벨을 추가하는 일 (국도 차선 성능은 이번에 측정하지 않는다)
- 차량 등 가림 처리, SAM·에지 기반 경계 보정 (파일럿 결과를 보고 필요하면 후속 작업)
- 모델 학습 코드 변경
- 244서버에 대한 쓰기 작업 일체

## 2. 조사로 확인한 사실

2026-12-14 기준 244서버(`192.168.0.244`)는 접속되지 않았다. 아래는 로컬 덤프(`AI_CCTV/인빅test/db-old-20261208b/mapeye-db-busan-20261208_1744.tgz`, `mapeye-hdmap-20261204b/HDMAP_INFO.sql.gz`)에서 확인했다.

- `CALIB_PRESET`에 기준 프레임(`referenceFrame`, base64 JPEG, 720×480)과 카메라 파라미터(`cameraMatrix`, `rotationVector`, `translationVector`, `homographyMatrix`, FOV, pitch/yaw/roll, `calibX/Y/Z`)가 같은 행에 있다. `CALIB_RESULT`에도 `referenceFrame`과 자세 값이 있다.
- 부산경남본부 덤프: 카메라 885대, `CALIB_PRESET` 885행, `CALIB_RESULT` 1,741행.
- `HDMAP_INFO`는 약 68만 행이다. 지오메트리는 UTM52N 2D(`GMTR_2D_INFO`)이고 높이는 `GMTR_Z_INFO`에 꼭짓점별로 따로 있다.

| 타입 | 행 수 |
|---|---|
| `B2_SURFACELINEMARK` | 245,147 |
| `A2_LINK` | 138,315 |
| `B3_SURFACEMARK` | 62,880 |
| `A3_DRIVEWAYSECTION` | 547 |

- `A3`(도로면 폴리곤)가 547개뿐이라 road 영역은 다른 피처에서 만들어야 한다.
- `black_data`의 라벨맵 3개는 전부 `background`, `road` 두 클래스뿐이다. `PROJECT_MAP.md`의 "원본 8클래스" 서술과 다르며, 국도 쪽에는 lane·crosswalk 정답이 없다.
- 244 인수인계 문서에 비정상 캘리브 사례가 있다 (FOV 1°, 위치 397m 오차, 다른 카메라 자리의 캘리브를 빌려온 경우).

### 구현 전에 대조할 것

대조 결과 (2026-12-14):

- mapeye 소스(`HDMapStyles.ts`, `B3SurfaceMark.ts`)에서 확인됨: `B2` 530 정지선, `B3` 5321 횡단보도, `B2` type 111 황색 실선 / 211 백색 실선 / 212 백색 점선.
- 확인되지 않음: `B2` 501, 503, 505, 506의 뜻. 표준을 기억으로 옮긴 것이다. 다만 데이터의 kind×type 교차표는 이 해석과 맞는다 (503의 92%가 백색 점선, 505의 95%가 백색 실선).
- 501은 "중앙선"으로 봤지만 85%가 백색 실선이다. 고속도로에서는 중앙분리대 쪽 선일 가능성이 있어, 파일럿 오버레이에서 위치를 확인한 뒤 `center_line`으로 둘지 정한다.

| 코드 | 뜻(추정) | 행 수 |
|---|---|---|
| `B2` 505 | 길가장자리구역선 | 91,882 |
| `B2` 503 | 차선 | 59,380 |
| `B2` 501 | 중앙선 | 43,978 |
| `B2` 506 | 진로변경제한선 | 34,966 |
| `B2` 530 | 정지선 | 2,509 |
| `B3` 5321 | 횡단보도 | 2,465 |

## 3. 클래스와 출력

`src/road_topology/core/types.py`의 기존 `CLASS_NAMES`를 그대로 쓴다.

| ID | 클래스 | HD맵 원천 | 그리는 방법 |
|---|---|---|---|
| 0 | background | 그 외 | 기본값 |
| 1 | road | `A2_LINK` | 차로 중심선을 차로 폭만큼 벌린 띠 (`A3`는 547개뿐이라 v1에서 쓰지 않음) |
| 2 | lane | `B2` kind 503, 506 | 지면 폭 15cm 띠 |
| 3 | center_line | `B2` kind 501 | 지면 폭 15cm 띠 |
| 4 | stop_line | `B2` kind 530 | 지면 폭 40cm 띠 |
| 5 | crosswalk | `B3` kind 5321 | 면 그대로 |
| 255 | ignore | 카메라에서 300m 밖 | 손실에서 제외 |

- 그리는 순서: road → crosswalk → lane → center_line → stop_line. 뒤에 그린 것이 덮는다.
- 투영 후 폭이 1픽셀 미만인 구간은 그리지 않는다.
- 표에 없는 `B2` kind(505 길가장자리선 포함)는 이번 버전에서 그리지 않는다. 그 자리는 아래에 깔린 road 또는 background로 남는다.
- road 반폭은 링크에 연결된 좌우 `B2` 선(`l_LinkId`, `r_LinkId`)까지의 거리로 정한다. 찾지 못하면 1.8m를 쓴다.
- 갓길을 road에 포함할지는 파일럿에서 `black_data` 라벨 기준과 비교해 정한다.

출력 구조는 기존 `RoadTopologyDataset`이 그대로 읽는 형태다.

```
data/hdmap_proj_v1/
├── train|val|test/
│   ├── images/   <cctvId>__<presetId>.jpg   기준 프레임 원본
│   └── masks/    <cctvId>__<presetId>.png   단일 채널, 값 0~5와 255
├── manifest.csv   카메라별 본부, 필터 지표, 통과 여부, 탈락 사유, split
└── overlays/      검수용 오버레이 (통과·탈락 모두)
```

- split은 `cctvId` 해시로 정한다 (약 80/10/10). 본부를 나중에 추가해도 기존 카메라의 split이 바뀌지 않는다.
- 국도 평가 때는 예측의 1~5번 클래스를 road로 합쳐 binary GT와 비교한다.

## 4. 투영

좌표 규약은 mapeye 소스(`mapeye-calib/.../cv/CameraProjectionUtils.java`, `mapeye-common/.../util/Pinhole.java`)에서 확인했다 (2026-12-14 개정).

- 투영은 **FOV + pitch/yaw/roll + `calibX/Y/Z`**로 한다. mapeye가 화면 오버레이를 그릴 때 쓰는 식과 같다.
- `rotationVector`, `translationVector`는 쓰지 않는다. mapeye가 Three.js 축 기준 회전과 UTM 위치를 섞어 저장한 값이라 `cv2.projectPoints`에 그대로 넣으면 틀린다.
- 축: UTM (동, 북, 고도) → 카메라 기준 (동, 고도, −북). 회전은 `R = Ry(yaw)·Rx(pitch)·Rz(roll)`(카메라→월드)이고 투영에는 전치를 쓴다. 카메라는 −Z를 본다.
- 내부 파라미터: 세로 FOV 기준 `f = (H/2) / tan(FOV/2)`, 주점은 영상 중심, 왜곡 없음.
- 높이: 카메라 `calibZ`와 HD맵 Z 모두 DB의 절대 고도를 그대로 쓴다 (mapeye의 A2·차선 레이어와 같은 규칙).
- `homographyMatrix`는 영상 픽셀 → 지면 UTM 방향이며, 위 자세로 투영한 점들에서 맞춘 값이다.

카메라 1대당 절차:

1. 카메라 위치 반경 400m 안의 피처를 고른다. `HDMAP_INFO`는 처음 한 번 파싱해 캐시하고 이후 bbox로 거른다.
2. 선을 2m 이하 조각으로 나눈다. 카메라 앞 1m 이내이거나 뒤쪽인 조각은 버린다.
3. 조각을 3D 사각형 띠로 만들어 위 식으로 투영하고 `cv2.fillConvexPoly`로 칠한다.

## 5. 품질 필터

통과한 preset만 데이터셋에 넣는다. 모든 지표는 `manifest.csv`에 남긴다.

- `CCTV_META` 위치와 `calibX/Y`의 거리(`cam_dist_m`)는 참고용으로만 기록한다. 보정에 쓴 `calibX/Y`가 맞는 값이므로 멀거나 메타 위치가 없어도 탈락시키지 않는다 (v2-fix-6, 예전 `borrowed_calib`·`no_meta_position` 사유와 `--max-cam-dist` 삭제).

| 단계 | 조건 (초기값) | 걸러내는 것 |
|---|---|---|
| 메타 | `enabled=1`, `status=CALIBRATED`, `referenceFrame` 있음 | 미완료 캘리브 |
| 메타 | FOV 2°~120° | 비정상 FOV |
| 자기 일관성 (참고) | 자세로 투영한 위치와 `homographyMatrix` 역변환 위치의 차이 중앙값을 manifest `h_err_px`에 기록만 한다 | 탈락 사유가 아니다 (2026-12-14 사용자 결정). 두 저장값이 서로 다른지만 알려 주고 라벨이 영상과 맞는지는 말해 주지 않는다. CVAT에서 값이 큰 것부터 검수한다 |
| 내용 | road가 화면의 3% 이상, lane 계열 픽셀 존재 | 지도가 화면에 없음 |
| 영상 (선택) | 투영 road와 기존 road 모델 예측의 IoU 0.5 이상 | 정합 불량 |

- 임계값은 파일럿 20대에서 눈으로 본 합격 여부와 지표를 비교해 조정한다.
- 영상 필터는 `--road-pred-dir`(미리 만들어 둔 road 예측 마스크 폴더)를 줄 때만 동작한다. 예측을 만드는 절차는 파일럿 결과를 보고 필요할 때 따로 정한다.

## 6. 코드와 실행

- `scripts/build_hdmap_dataset.py` 하나에 덤프 파싱, 필터, 투영, 저장, manifest 작성을 담는다.
- 인자: `--db-dump`(여러 개 가능), `--hdmap-dump`, `--out`, `--limit`, `--overwrite`, `--road-pred-dir`(선택), `--selfcheck`.
- `CCTV_META`에서는 `cctvId`, 위치, 해상도만 읽는다. `rtspUrl`과 PTZ 계정 컬럼은 읽지도 내보내지도 않는다.

진행 순서:

1. 파일럿 20대 (부산경남 덤프): 좌표 규약, Z 기준, 갓길 포함 여부, 임계값 확정.
2. 부산경남 전체 885대: 통과율과 탈락 사유 분포 확인.
3. 로컬의 나머지 본부 덤프로 확장. 244 접속이 되면 최신 덤프로 재실행.
4. 국도 HD맵을 받으면 같은 스크립트로 추가.

## 7. 검증

- `--selfcheck`: 가상 카메라에서 알려진 3D 점이 계산된 픽셀에 찍히는지, 카메라 뒤 조각이 버려지는지, 마스크 값이 `{0..5, 255}`뿐인지 assert.
- 산출물: 마스크가 단일 채널이고 이미지와 크기가 같은지, `RoadTopologyDataset(root, "train")`로 한 배치가 로드되는지 확인.
- 사람 검수: 통과분 무작위 50장의 오버레이를 보고 쓸 만한 비율을 기록. 낮으면 필터를 조이거나 보정 단계를 검토.

## 7-1. 파일럿과 전체 실행 결과 (2026-12-14)

- 투영 방향과 높이 기준은 맞다. 다만 저장된 캘리브 정밀도가 지면 기준 1~2m 수준이라 차선 라벨은 실제 차선에서 반 차로쯤 벗어난다. 사용자가 이 수준을 받아들였고, 카메라별 자세 보정은 하지 않기로 했다 (시험에서 20대 중 1대만 보정이 확인됨).
- 대상은 부산경남만이 아니라 9개 본부 전체다. 로컬 12/08자 덤프 4,166대 중 3,151대가 통과했다 (train 2,509 / val 341 / test 301). 탈락 사유는 위치 100m 초과 617건, homography 불일치 400건, 미캘리브 43건 순이다 (중복 포함).
- 통과분의 90%(2,850대)가 터널 카메라(`TC-`)이고 일반 구간(`C-`)은 300대다.
- 터널에서는 카메라가 있는 굴의 차로만 그린다. 가장 가까운 링크의 `roadType`이 `"2"`이면, 그 링크와 좌우 인접 또는 노드로 이어진 링크만 남긴다.
- 클래스별 픽셀 비율: road 29.1%, lane 0.88%, center_line 0.56%, ignore 3.8%. stop_line과 crosswalk는 각각 3장에만 있다.
- 미확정: `B2` 501은 고속도로에서 왼쪽 가장자리선 자리에 그려진다. `center_line`으로 둘지, 갓길을 road에 넣을지는 학습 전에 정한다.

## 8. 알려진 한계

- 통과 기준 안의 캘리브 오차는 라벨 오차로 남는다. 원거리 차선이 특히 민감하다.
- 차량, 표지판, 방음벽에 가려진 부분도 지도대로 칠해진다.
- 지도 제작 이후 차선이 바뀐 구간은 틀린 라벨이 된다.
- 고속도로에는 횡단보도가 거의 없어 crosswalk 표본이 적을 것으로 예상된다.
- 기준 프레임은 preset당 1장이라 시간대·날씨 다양성은 제한된다.

## 9. v2: 방향×차로 클래스, zone 레이어, CVAT (2026-12-14)

사용자 요청으로 v1(6클래스)을 아래로 바꿨다. 산출물은 `data/hdmap_proj_v2`다. 세부 설계는 `.omc/plans/hdmap-v2-design.md`, mapeye의 영역 생성 규칙 조사는 `.omc/research/mapeye-zone-rules.md`에 있다.

### semantic 클래스 (`masks/`, 서로 겹치지 않음)

| id | 이름 | 원천 |
|---|---|---|
| 0 | background | |
| 1 | road_unknown | `laneNo`가 없거나 90 이상, 방향을 정할 수 없는 링크 |
| 2, 3, 4 | approach_lane1, approach_lane2, approach_lane3plus | 카메라로 다가오는 차로 |
| 5, 6, 7 | recede_lane1, recede_lane2, recede_lane3plus | 카메라에서 멀어지는 차로 |
| 8 | lane_marking | `B2` 501, 503, 506 |
| 9 | stop_line | `B2` 530 |
| 10 | crosswalk | `B3` 5321 |
| 255 | ignore | 300m 밖 |

- 방향은 링크 꼭짓점 순서(주행 방향)를 따라갈 때 카메라 깊이가 줄면 approach, 늘면 recede로 정한다. 꼭짓점 순서가 주행 방향이라는 전제는 좌우 이웃 속성으로 검증했다 (13.8만 링크에서 99.99% 일치). 파일럿에서 화면 글자의 방향 화살표와도 맞았다.
- 501은 고속도로에서 왼쪽 가장자리선 자리에 그려지므로 lane_marking에 합쳤다. 중앙분리대 쪽은 lane1 영역이 알려 준다.

### zone 레이어 (`zones/`, 비트마스크, 서로 겹침)

| 비트값 | 이름 | 규칙 |
|---|---|---|
| 1 | detection_area | 본선 링크(linkType 1~6, 13, 14, 99. mapeye `isMainline` 목록. 화면에 목록 링크가 하나도 없는 다른 코드 체계 구간(linkType 100~104, 300)에서는 휴게소·졸음쉼터 7~12 만 빼고 모두)를 진행방향 왼쪽 3.25m, 오른쪽 5.25m(차로 반폭 1.75 + 갓길 3.5)에 여유 2m씩을 더해 넓힌 뒤, 화면에서 볼록 껍질 하나로 묶은 영역 |
| 2 | signal_wait | 교차로 안 링크(`linkType` 1)의 시작 노드에서 거슬러 50m 구간. 떨어진 덩어리마다 볼록 껍질로 채운다 |
| 4 | merge | 합류/분기 노드(`A1` `nodeType` 7)로 들어오는 링크가 2개 이상일 때 가장 오른쪽 링크와 이전 링크(2 hop, 120m 이하) |
| 8 | diverge | 같은 노드에서 나가는 링크가 2개 이상일 때 가장 오른쪽 링크와 다음 링크 |

mapeye의 DETECT_ZONE, SIGNAL_WAIT, MERGE_DIVERGE 생성 규칙을 따랐다. 다른 점: shapely가 없어 버퍼·close 연산 대신 띠 래스터화로 근사했고(detection_area 왼쪽 여유 1.5m가 mapeye의 close 3.0m를 대신한다), mapeye는 합류와 분기를 한 타입으로 저장하지만 여기서는 나눴다. detection_area와 signal_wait는 사용자 요청으로 볼록하게 만든다(분리된 상·하행 사이, 곡선 안쪽도 detection_area에 들어간다). CVAT로 내보낼 때 차로 면은 클래스가 같아도 차로 번호별로 polygon을 따로 낸다(lane3plus의 3·4·5차로). 학습용 마스크의 클래스는 그대로다.

### CVAT

- 빌드할 때 `cvat/<본부>/images.zip`, `cvat/<본부>/annotations.xml`(CVAT for images 1.1), `cvat/labels.json`을 쓴다. 통과한 preset만 들어간다.
- 차로 면, zone, crosswalk, ignore는 polygon, lane_marking과 stop_line은 polyline이다.
- 절차: CVAT에서 `labels.json` 내용으로 라벨을 만들고, `images.zip`으로 작업을 만든 뒤 `annotations.xml`을 "CVAT 1.1" 형식으로 올린다. 검수 후 같은 형식으로 내려받아 `python scripts/build_hdmap_dataset.py --import-cvat <xml 또는 zip> --out data/hdmap_proj_v2`로 마스크에 반영한다.
- 투영은 됐지만 자동 탈락한 이미지는 `rejected/{images,masks,zones}`에 저장하고(학습 split 아님), 통과분과 따로 `cvat/<본부>_fail/`로 내보낸다. mask가 없는 탈락(not_calibrated, bad_frame, bad_fov)은 내보내지 않는다.
- `labels.json`에 이미지 태그 `include`, `exclude`(tag 타입)가 있다. 내보낼 때는 태그를 붙이지 않는다.
- 가져올 때 이미지는 split들과 `rejected/`에서 찾는다. `exclude` → split에 있던 이미지는 `rejected/`로(오버레이는 `overlays/fail`), `include` → `rejected/`에 있던 이미지는 `manifest.csv`의 split 열로(오버레이는 `overlays/pass`), 태그 없음 → 있던 자리에 도형만 반영한다. 즉 탈락 이미지는 `include`를 붙여야 학습셋에 들어간다.
- 두 태그가 함께 있으면 그 이미지는 건너뛴다. `manifest.csv`는 고치지 않고, 옮긴 이미지는 `cvat_moved.csv`(stem,from,to)에 누적한다. 세 파일을 다 쓴 뒤에만 기록한다.
- 가져올 때 polyline은 고정 두께(lane_marking 2px, stop_line 3px)로 다시 그려지므로, 가져온 마스크의 차선은 투영으로 만든 원본보다 얇다.

### v2 결과 (코드 `b099e06`, 2026-12-14)

- 사용자 결정으로 자동 탈락은 라벨을 만들 수 없거나 비어 있는 경우만 남겼다: 미캘리브, 화각 이상, 차선 없음, 도로 3% 미만. 카메라 위치 거리(`cam_dist_m`)와 homography 차이(`h_err_px`)는 manifest에 참고 값으로만 남기고, 포함 여부는 CVAT에서 사람이 정한다.
- 처리 4,166건 중 4,099건 통과 (train 3,272 / val 432 / test 395). 탈락 67건: 미캘리브 43, 차선 없음 17, 도로·차선 없음 4, 도로 없음 2, 화각 이상 1. 그중 라벨이 만들어진 23건은 `rejected/`와 `cvat/<본부>_fail/`에 있다.
- semantic 보유 장수: approach_lane1/2/3plus 947 / 940 / 375, recede_lane1/2/3plus 3,947 / 3,944 / 692, road_unknown 97, lane_marking 4,099, stop_line 4, crosswalk 5. 픽셀 비율은 recede 합 25.8%, approach 합 2.7%, lane_marking 1.43%, ignore 3.91%다.
- zone 보유 장수: detection_area 4,099 (픽셀 57.3%, 볼록 영역 적용 뒤), signal_wait 2, merge 147, diverge 158.
- CVAT: 통과 9개 패키지 4,099장, 탈락 7개 패키지 23장, polygon 22,935개, polyline 14,710개, 372MB.

알려진 한계:

- signal_wait와 stop_line, crosswalk는 고속도로 데이터라 거의 없다. 국도 HD맵이 들어와야 학습할 수 있다.
- approach가 recede보다 훨씬 적다 (터널 카메라가 대부분 하류를 본다). 학습할 때 클래스 가중치가 필요하다.
- 다른 코드 체계 구간 59장(대구 49, 전북 10. linkType 100~104, 300)은 코드 뜻을 몰라 휴게소가 detection_area에 들어가거나(예: 영덕휴게소) 반대편 굴이 걸러지지 않는다(예: 남정2터널). CVAT에서 먼저 검수한다. 목록은 `.omc/outputs/architect-final.md` M1에 있다.
- `--overwrite`로 다시 빌드하면 CVAT에서 가져온 검수 결과가 지워진다.
- 5px 미만의 선 조각과 20px² 미만의 zone 조각은 CVAT로 내보내지 않는다.
