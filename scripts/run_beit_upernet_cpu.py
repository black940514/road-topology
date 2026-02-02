#!/usr/bin/env python3
"""
BEiT-Large와 UperNet-Swin 모델 CPU 전용 inference
MPS 호환성 문제로 인해 CPU에서만 실행
"""

import os
import sys
import time
import json
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm

# Force CPU
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import torch
torch.set_default_device('cpu')

# 경로 설정
BASE_DIR = Path(__file__).parent.parent
IMAGE_DIR = BASE_DIR / "output_dir3"
OUTPUT_DIR = BASE_DIR / "results" / "benchmark_output_dir3" / "predictions"

# Cityscapes road class
CITYSCAPES_ROAD_ID = 0
# ADE20K road class (floor, road, etc.)
ADE20K_ROAD_IDS = [3, 6, 11, 52]  # floor, road, sidewalk, path

def create_overlay(image: Image.Image, mask: np.ndarray, color=(0, 255, 0), alpha=0.4) -> Image.Image:
    """마스크 오버레이 생성"""
    overlay = np.array(image.convert('RGB')).copy()
    mask_3d = np.stack([mask] * 3, axis=-1)
    color_mask = np.array(color)
    overlay = np.where(mask_3d,
                       (overlay * (1 - alpha) + color_mask * alpha).astype(np.uint8),
                       overlay)
    return Image.fromarray(overlay)


class BEiTModelCPU:
    """BEiT model (CPU only) - ADE20K trained"""
    def __init__(self):
        from transformers import BeitForSemanticSegmentation, BeitImageProcessor

        model_id = "microsoft/beit-large-finetuned-ade-640-640"
        print("Loading BEiT-Large on CPU...")
        self.processor = BeitImageProcessor.from_pretrained(model_id)
        self.model = BeitForSemanticSegmentation.from_pretrained(model_id)
        self.model.eval()
        self.name = "BEiT-Large"
        self.output_dir = OUTPUT_DIR / "beit_large"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def predict(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        # ADE20K road-like classes (floor, road, sidewalk, path)
        road_mask = np.isin(pred, ADE20K_ROAD_IDS)
        return road_mask


class UperNetModelCPU:
    """UperNet-Swin model (CPU only) - ADE20K trained"""
    def __init__(self):
        from transformers import UperNetForSemanticSegmentation, SegformerImageProcessor

        model_id = "openmmlab/upernet-swin-large"
        print("Loading UperNet-Swin-Large on CPU...")
        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        self.model = UperNetForSemanticSegmentation.from_pretrained(model_id)
        self.model.eval()
        self.name = "UperNet-Swin"
        self.output_dir = OUTPUT_DIR / "upernet_swin"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def predict(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        # ADE20K road-like classes
        road_mask = np.isin(pred, ADE20K_ROAD_IDS)
        return road_mask


def benchmark_model(model, image_paths: list) -> dict:
    """모델 벤치마크 및 결과 저장"""
    results = {
        "model": model.name,
        "device": "cpu",
        "total_images": len(image_paths),
        "total_time": 0,
        "per_image_results": []
    }

    total_start = time.time()

    for img_path in tqdm(image_paths, desc=f"Benchmarking {model.name}"):
        image = Image.open(img_path).convert('RGB')
        stem = img_path.stem

        start = time.time()
        road_mask = model.predict(image)
        elapsed = time.time() - start

        # 결과 저장
        total_pixels = road_mask.size
        road_pixels = road_mask.sum()
        coverage = (road_pixels / total_pixels) * 100

        # 오버레이 저장
        overlay = create_overlay(image, road_mask)
        overlay.save(model.output_dir / f"{stem}_overlay.png")

        # 마스크 저장
        mask_img = Image.fromarray((road_mask * 255).astype(np.uint8))
        mask_img.save(model.output_dir / f"{stem}_mask.png")

        results["per_image_results"].append({
            "image": img_path.name,
            "inference_time": elapsed,
            "coverage_pct": coverage
        })

    results["total_time"] = time.time() - total_start
    results["avg_time_per_image"] = results["total_time"] / len(image_paths)
    results["fps"] = len(image_paths) / results["total_time"]
    results["avg_coverage"] = np.mean([r["coverage_pct"] for r in results["per_image_results"]])

    return results


def main():
    print("=" * 60)
    print("BEiT-Large & UperNet-Swin CPU Inference")
    print("=" * 60)

    # 이미지 로드
    image_paths = sorted(IMAGE_DIR.glob("*.jpg"))
    print(f"Found {len(image_paths)} images")

    all_results = []

    # BEiT-Large
    try:
        beit = BEiTModelCPU()
        beit_results = benchmark_model(beit, image_paths)
        all_results.append(beit_results)
        print(f"\n✅ {beit.name}: {beit_results['fps']:.2f} FPS, {beit_results['avg_coverage']:.2f}% avg coverage")
    except Exception as e:
        print(f"❌ BEiT-Large failed: {e}")

    # UperNet-Swin
    try:
        upernet = UperNetModelCPU()
        upernet_results = benchmark_model(upernet, image_paths)
        all_results.append(upernet_results)
        print(f"\n✅ {upernet.name}: {upernet_results['fps']:.2f} FPS, {upernet_results['avg_coverage']:.2f}% avg coverage")
    except Exception as e:
        print(f"❌ UperNet-Swin failed: {e}")

    # 결과 저장
    results_file = OUTPUT_DIR.parent / "beit_upernet_results.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n📁 Results saved to: {results_file}")

    # 요약
    print("\n" + "=" * 60)
    print("SUMMARY (CPU)")
    print("=" * 60)
    print(f"{'Model':<20} {'FPS':>10} {'Avg Coverage':>15}")
    print("-" * 50)
    for r in all_results:
        print(f"{r['model']:<20} {r['fps']:>10.2f} {r['avg_coverage']:>14.2f}%")


if __name__ == "__main__":
    main()
