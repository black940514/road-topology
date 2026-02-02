#!/usr/bin/env python3
"""
4개 모델 비교 이미지 생성 스크립트
- SegFormer-B5, Mask2Former, OneFormer, DPT-Large
- output_dir3 전체 이미지에 대해 2x2 그리드 비교 이미지 생성
"""

import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from tqdm import tqdm

# 경로 설정
BASE_DIR = Path(__file__).parent.parent
RESULTS_DIR = BASE_DIR / "results" / "benchmark_output_dir3"
OUTPUT_DIR = RESULTS_DIR / "comparison_4models"
INPUT_DIR = BASE_DIR / "output_dir3"

# 4개 모델 (표시명 -> 디렉토리명 매핑)
MODELS = {
    "SegFormer-B5": "segformer_b5",
    "Mask2Former": "mask2former",
    "OneFormer": "oneformer",
    "DPT-Large": "dpt_large",
}
MODEL_COLORS = {
    "SegFormer-B5": (0, 255, 0),      # Green
    "Mask2Former": (255, 165, 0),      # Orange
    "OneFormer": (138, 43, 226),       # Purple
    "DPT-Large": (0, 191, 255),        # DeepSkyBlue
}
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

def get_font(size=24):
    """시스템 폰트 가져오기"""
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for font_path in font_paths:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size)
            except:
                pass
    return ImageFont.load_default()

def create_comparison_grid(image_name: str, output_path: Path) -> bool:
    """4개 모델 비교 그리드 생성"""
    stem = Path(image_name).stem

    # 각 모델의 overlay 이미지 찾기
    model_images = {}
    for display_name, dir_name in MODELS.items():
        model_dir = PREDICTIONS_DIR / dir_name
        overlay_path = model_dir / f"{stem}_overlay.png"
        if overlay_path.exists():
            model_images[display_name] = Image.open(overlay_path)
        else:
            print(f"  Missing: {overlay_path}")
            return False

    if len(model_images) != 4:
        return False

    # 원본 이미지 크기 가져오기
    sample_img = list(model_images.values())[0]
    img_w, img_h = sample_img.size

    # 2x2 그리드 생성 (라벨 공간 포함)
    label_height = 40
    padding = 10
    grid_w = img_w * 2 + padding * 3
    grid_h = (img_h + label_height) * 2 + padding * 3

    grid = Image.new('RGB', (grid_w, grid_h), (30, 30, 30))
    draw = ImageDraw.Draw(grid)
    font = get_font(28)
    small_font = get_font(18)

    # 이미지 배치 (2x2)
    positions = [
        (padding, padding + label_height),                          # 좌상
        (padding + img_w + padding, padding + label_height),        # 우상
        (padding, padding * 2 + img_h + label_height * 2),          # 좌하
        (padding + img_w + padding, padding * 2 + img_h + label_height * 2),  # 우하
    ]

    for i, model in enumerate(MODELS.keys()):
        x, y = positions[i]
        img = model_images[model]
        grid.paste(img, (x, y))

        # 모델 라벨 추가
        label_y = y - label_height + 5
        color = MODEL_COLORS[model]
        draw.text((x + 10, label_y), model, fill=color, font=font)

    # 타이틀 추가
    title = f"Road Segmentation Comparison: {stem}"
    title_bbox = draw.textbbox((0, 0), title, font=small_font)
    title_w = title_bbox[2] - title_bbox[0]
    draw.text(((grid_w - title_w) // 2, 5), title, fill=(200, 200, 200), font=small_font)

    # 저장
    grid.save(output_path)

    # 메모리 해제
    for img in model_images.values():
        img.close()

    return True

def main():
    # 출력 디렉토리 생성
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 입력 이미지 목록
    input_images = sorted(INPUT_DIR.glob("*.jpg"))
    print(f"총 {len(input_images)}개 이미지 처리 예정")

    success_count = 0
    skip_count = 0

    for img_path in tqdm(input_images, desc="4-Model Comparison 생성"):
        stem = img_path.stem
        output_path = OUTPUT_DIR / f"{stem}_comparison_4models.png"

        # 이미 존재하면 스킵
        if output_path.exists():
            skip_count += 1
            continue

        if create_comparison_grid(img_path.name, output_path):
            success_count += 1
        else:
            print(f"\n⚠️  {stem}: 일부 모델 결과 누락")

    print(f"\n✅ 완료: {success_count}개 생성, {skip_count}개 스킵")
    print(f"📁 출력 경로: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
