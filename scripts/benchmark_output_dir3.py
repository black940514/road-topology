#!/usr/bin/env python3
"""
Road Segmentation Model Benchmark on output_dir3 Images
Evaluates multiple models without ground truth: SegFormer-B0/B2/B3/B5, Mask2Former, DPT-Large, BEiT-Large, UperNet-Swin, OneFormer, SAM
Compares inference time, road coverage, and visual quality
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def get_device():
    """Get available device (MPS for Mac, CUDA for GPU, else CPU)"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def try_with_cpu_fallback(model_class, device):
    """Try to create model on device, fall back to CPU if MPS fails"""
    try:
        return model_class(device)
    except Exception as e:
        if "MPS" in str(e) or "mps" in str(e):
            print(f"MPS not supported, falling back to CPU...")
            return model_class(torch.device("cpu"))
        raise


def load_images_from_dir(image_dir: str, max_images: int = None) -> List[str]:
    """Load all .jpg and .png images from directory"""
    image_dir = Path(image_dir)

    images = []
    for ext in ["*.jpg", "*.png"]:
        images.extend(sorted(image_dir.glob(ext)))

    images = [str(p) for p in images if not p.name.startswith('.')]

    if max_images:
        images = images[:max_images]

    return images


def create_colored_overlay(image: Image.Image, mask: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """Create colored overlay of segmentation mask on original image"""
    overlay = image.copy().convert("RGBA")

    # Create colored mask (green for road)
    colored_mask = np.zeros((*mask.shape, 4), dtype=np.uint8)
    colored_mask[mask > 0] = [0, 255, 0, int(alpha * 255)]  # Green with alpha

    mask_img = Image.fromarray(colored_mask, mode="RGBA")
    overlay.paste(mask_img, (0, 0), mask_img)

    return overlay.convert("RGB")


def compute_road_coverage(mask: np.ndarray) -> float:
    """Compute percentage of image covered by road"""
    total_pixels = mask.size
    road_pixels = np.sum(mask > 0)
    return (road_pixels / total_pixels) * 100.0


class SegFormerModel:
    """SegFormer model wrapper"""
    def __init__(self, variant: str = "b2", device: torch.device = None):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.device = device or get_device()
        self.variant = variant

        model_id = f"nvidia/segformer-{variant}-finetuned-cityscapes-1024-1024"
        print(f"Loading SegFormer-{variant.upper()}...")

        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        self.name = f"SegFormer-{variant.upper()}"
        self.road_class_id = 0  # Cityscapes road class

    def predict(self, image: Image.Image) -> np.ndarray:
        """Predict road mask from image"""
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        # Road class (0 in Cityscapes)
        road_mask = (pred == self.road_class_id).astype(np.uint8)
        return road_mask


class Mask2FormerModel:
    """Mask2Former model wrapper"""
    def __init__(self, device: torch.device = None):
        from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

        self.device = device or get_device()

        model_id = "facebook/mask2former-swin-large-cityscapes-semantic"
        print("Loading Mask2Former-Swin-Large...")

        self.processor = Mask2FormerImageProcessor.from_pretrained(model_id)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        self.name = "Mask2Former"
        self.road_class_id = 0

    def predict(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        pred = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[image.size[::-1]]
        )[0].cpu().numpy()

        road_mask = (pred == self.road_class_id).astype(np.uint8)
        return road_mask


class DPTModel:
    """DPT-Large model wrapper"""
    def __init__(self, device: torch.device = None):
        from transformers import DPTForSemanticSegmentation, DPTImageProcessor

        self.device = device or get_device()

        model_id = "Intel/dpt-large-ade"
        print("Loading DPT-Large...")

        self.processor = DPTImageProcessor.from_pretrained(model_id)
        self.model = DPTForSemanticSegmentation.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        self.name = "DPT-Large"
        self.road_class_id = 6  # ADE20K road class

    def predict(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        road_mask = (pred == self.road_class_id).astype(np.uint8)
        return road_mask


class BEiTModel:
    """BEiT model wrapper"""
    def __init__(self, device: torch.device = None):
        from transformers import BeitForSemanticSegmentation, BeitImageProcessor

        self.device = device or get_device()
        model_id = "microsoft/beit-large-finetuned-ade-640-640"
        print("Loading BEiT-Large...")

        self.processor = BeitImageProcessor.from_pretrained(model_id)
        self.model = BeitForSemanticSegmentation.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        self.name = "BEiT-Large"
        self.road_class_id = 6  # ADE20K road class

    def predict(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        road_mask = (pred == self.road_class_id).astype(np.uint8)
        return road_mask


class UperNetModel:
    """UperNet model wrapper"""
    def __init__(self, device: torch.device = None):
        from transformers import UperNetForSemanticSegmentation, SegformerImageProcessor

        self.device = device or get_device()
        model_id = "openmmlab/upernet-swin-large"
        print("Loading UperNet-Swin-Large...")

        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        self.model = UperNetForSemanticSegmentation.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        self.name = "UperNet-Swin"
        self.road_class_id = 6  # ADE20K road class

    def predict(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        logits = outputs.logits
        upsampled = torch.nn.functional.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        pred = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        road_mask = (pred == self.road_class_id).astype(np.uint8)
        return road_mask


class OneFormerModel:
    """OneFormer model wrapper for Cityscapes"""
    def __init__(self, device: torch.device = None):
        from transformers import OneFormerProcessor, OneFormerForUniversalSegmentation

        self.device = device or get_device()
        model_id = "shi-labs/oneformer_cityscapes_swin_large"
        print("Loading OneFormer-Cityscapes...")

        self.processor = OneFormerProcessor.from_pretrained(model_id)
        self.model = OneFormerForUniversalSegmentation.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        self.name = "OneFormer"
        self.road_class_id = 0  # Cityscapes road class

    def predict(self, image: Image.Image) -> np.ndarray:
        # OneFormer requires task_inputs for semantic segmentation
        inputs = self.processor(images=image, task_inputs=["semantic"], return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        pred = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=[image.size[::-1]]
        )[0].cpu().numpy()

        road_mask = (pred == self.road_class_id).astype(np.uint8)
        return road_mask


class SAMModel:
    """SAM model wrapper for road segmentation"""
    def __init__(self, model_type: str = "vit_b", device: torch.device = None):
        try:
            from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
        except ImportError:
            raise ImportError(
                "segment_anything not installed. Install with: pip install git+https://github.com/facebookresearch/segment-anything.git"
            )

        self.device = device or get_device()
        self.model_type = model_type

        # Check if weights exist
        checkpoint_dir = Path("./models/sam")
        filenames = {
            "vit_h": "sam_vit_h_4b8939.pth",
            "vit_l": "sam_vit_l_0b3195.pth",
            "vit_b": "sam_vit_b_01ec64.pth",
        }
        checkpoint = checkpoint_dir / filenames.get(model_type, filenames["vit_b"])

        if not checkpoint.exists():
            raise FileNotFoundError(
                f"SAM weights not found at {checkpoint}. "
                f"Run: python scripts/download_models.py download --model sam_{model_type}"
            )

        print(f"Loading SAM-{model_type.upper()}...")

        # Load model - use CPU for loading, then move to device
        # Note: SAM may have MPS issues, fallback to CPU
        device_str = "cpu" if str(self.device) == "mps" else str(self.device)
        self._model = sam_model_registry[model_type](checkpoint=str(checkpoint))
        self._model.to(device=device_str)
        self._model.eval()

        self.mask_generator = SamAutomaticMaskGenerator(
            self._model,
            points_per_side=16,  # Lower for speed
            pred_iou_thresh=0.88,
            stability_score_thresh=0.95,
        )

        self.name = f"SAM-{model_type.upper()}"
        self.actual_device = device_str

    def predict(self, image: Image.Image) -> np.ndarray:
        """Predict road mask using auto-segmentation.

        Strategy: Use segment_everything, find largest mask in bottom half of image
        (roads typically appear in lower portions of CCTV images)
        """
        img_array = np.array(image)
        h, w = img_array.shape[:2]

        # Generate all masks
        masks_data = self.mask_generator.generate(img_array)

        if not masks_data:
            return np.zeros((h, w), dtype=np.uint8)

        # Find largest mask that has significant presence in bottom half
        best_mask = None
        best_score = 0

        for m in masks_data:
            mask = m["segmentation"]
            # Calculate area in bottom half
            bottom_half = mask[h//2:, :]
            bottom_area = np.sum(bottom_half)
            total_area = np.sum(mask)

            # Score based on bottom coverage and total size
            if total_area > 0:
                bottom_ratio = bottom_area / total_area
                # Prefer masks with >30% in bottom half
                if bottom_ratio > 0.3:
                    score = total_area * bottom_ratio
                    if score > best_score:
                        best_score = score
                        best_mask = mask

        if best_mask is None:
            # Fallback: just use largest mask
            best_mask = max(masks_data, key=lambda x: x["area"])["segmentation"]

        return best_mask.astype(np.uint8)


def benchmark_model(model, image_paths: List[str], output_dir: Path) -> Dict:
    """Benchmark a model on images without ground truth"""
    results = {
        "model_name": model.name,
        "device": str(model.device),
        "inference_times": [],
        "road_coverages": [],
        "image_results": [],
    }

    # Create model-specific output directory
    model_output_dir = output_dir / "predictions" / model.name.lower().replace("-", "_")
    model_output_dir.mkdir(parents=True, exist_ok=True)

    for img_path in tqdm(image_paths, desc=f"Benchmarking {model.name}"):
        image = Image.open(img_path).convert("RGB")
        img_name = Path(img_path).stem

        # Time inference
        start_time = time.time()
        pred_mask = model.predict(image)
        inference_time = time.time() - start_time

        # Compute road coverage
        coverage = compute_road_coverage(pred_mask)

        # Save prediction overlay
        overlay = create_colored_overlay(image, pred_mask, alpha=0.5)
        overlay_path = model_output_dir / f"{img_name}_overlay.png"
        overlay.save(overlay_path)

        # Save raw mask
        mask_img = Image.fromarray((pred_mask * 255).astype(np.uint8))
        mask_path = model_output_dir / f"{img_name}_mask.png"
        mask_img.save(mask_path)

        results["inference_times"].append(inference_time)
        results["road_coverages"].append(coverage)
        results["image_results"].append({
            "image": img_name,
            "inference_time": inference_time,
            "road_coverage": coverage,
        })

    # Aggregate metrics
    results["aggregate"] = {
        "avg_inference_time": float(np.mean(results["inference_times"])),
        "min_inference_time": float(np.min(results["inference_times"])),
        "max_inference_time": float(np.max(results["inference_times"])),
        "std_inference_time": float(np.std(results["inference_times"])),
        "fps": float(1.0 / np.mean(results["inference_times"])),
        "avg_road_coverage": float(np.mean(results["road_coverages"])),
        "min_road_coverage": float(np.min(results["road_coverages"])),
        "max_road_coverage": float(np.max(results["road_coverages"])),
        "std_road_coverage": float(np.std(results["road_coverages"])),
        "total_images": len(image_paths),
    }

    return results


def create_comparison_grid(image_paths: List[str], all_results: List[Dict], output_dir: Path, num_samples: int = 5):
    """Create side-by-side comparison grid for multiple models"""
    comparison_dir = output_dir / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    # Select sample images
    sample_paths = image_paths[:num_samples]

    for img_path in sample_paths:
        img_name = Path(img_path).stem
        original = Image.open(img_path).convert("RGB")

        # Load predictions from each model
        model_overlays = [original]
        model_names = ["Original"]

        for result in all_results:
            model_name = result["model_name"]
            model_dir_name = model_name.lower().replace("-", "_")
            overlay_path = output_dir / "predictions" / model_dir_name / f"{img_name}_overlay.png"

            if overlay_path.exists():
                overlay = Image.open(overlay_path)
                model_overlays.append(overlay)
                model_names.append(model_name)

        # Create grid
        n_models = len(model_overlays)
        w, h = original.size
        grid_width = w * n_models
        grid_height = h + 40  # Extra space for labels

        grid = Image.new("RGB", (grid_width, grid_height), color=(255, 255, 255))

        for i, (overlay, name) in enumerate(zip(model_overlays, model_names)):
            # Paste overlay
            grid.paste(overlay, (i * w, 40))

            # Add label
            draw = ImageDraw.Draw(grid)
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
            except:
                font = ImageFont.load_default()

            text = name
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_x = i * w + (w - text_width) // 2
            draw.text((text_x, 10), text, fill=(0, 0, 0), font=font)

        # Save grid
        grid_path = comparison_dir / f"{img_name}_comparison.png"
        grid.save(grid_path)
        print(f"Saved comparison: {grid_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark road segmentation models on output_dir3")
    parser.add_argument("--image-dir", default="/Users/kimtaeyoun/Bamboos/04_2026_withcharlie/road_topology/output_dir3",
                        help="Directory containing images")
    parser.add_argument("--output-dir", default="results/benchmark_output_dir3", help="Output directory")
    parser.add_argument("--max-images", type=int, default=None, help="Max images to process")
    parser.add_argument("--models", nargs="+",
                        default=["segformer-b0", "segformer-b2", "segformer-b3", "segformer-b5", "mask2former", "dpt", "beit", "upernet", "oneformer"],
                        choices=["segformer-b0", "segformer-b2", "segformer-b3", "segformer-b5", "mask2former", "dpt", "beit", "upernet", "oneformer", "sam"],
                        help="Models to benchmark")
    parser.add_argument("--comparison-samples", type=int, default=5, help="Number of sample comparison grids to generate")
    args = parser.parse_args()

    # Load images
    print("Loading images from output_dir3...")
    image_paths = load_images_from_dir(args.image_dir, args.max_images)
    print(f"Found {len(image_paths)} images")

    if len(image_paths) == 0:
        print("Error: No images found!")
        return

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    # Benchmark each model
    all_results = []

    model_classes = {
        "segformer-b0": lambda: SegFormerModel("b0", device),
        "segformer-b2": lambda: SegFormerModel("b2", device),
        "segformer-b3": lambda: SegFormerModel("b3", device),
        "segformer-b5": lambda: SegFormerModel("b5", device),
        "mask2former": lambda: try_with_cpu_fallback(Mask2FormerModel, device),
        "dpt": lambda: DPTModel(device),
        "beit": lambda: try_with_cpu_fallback(BEiTModel, device),
        "upernet": lambda: try_with_cpu_fallback(UperNetModel, device),
        "oneformer": lambda: try_with_cpu_fallback(OneFormerModel, device),
        "sam": lambda: SAMModel("vit_b", torch.device("cpu")),  # SAM runs on CPU only
    }

    for model_name in args.models:
        print(f"\n{'='*60}")
        print(f"Benchmarking {model_name}")
        print('='*60)

        try:
            model = model_classes[model_name]()
            results = benchmark_model(model, image_paths, output_dir)
            all_results.append(results)

            # Print summary
            print(f"\n{model.name} Results:")
            print(f"  Avg Inference Time:  {results['aggregate']['avg_inference_time']:.3f}s")
            print(f"  Min/Max Time:        {results['aggregate']['min_inference_time']:.3f}s / {results['aggregate']['max_inference_time']:.3f}s")
            print(f"  FPS:                 {results['aggregate']['fps']:.2f}")
            print(f"  Avg Road Coverage:   {results['aggregate']['avg_road_coverage']:.2f}%")
            print(f"  Min/Max Coverage:    {results['aggregate']['min_road_coverage']:.2f}% / {results['aggregate']['max_road_coverage']:.2f}%")

            # Clean up GPU memory
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

        except Exception as e:
            print(f"Error benchmarking {model_name}: {e}")
            import traceback
            traceback.print_exc()

    # Save results
    results_file = output_dir / "benchmark_results.json"
    with open(results_file, "w") as f:
        # Keep per-image results but remove raw arrays
        for r in all_results:
            r.pop("inference_times", None)
            r.pop("road_coverages", None)
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*80}")
    print("BENCHMARK SUMMARY")
    print('='*80)
    print(f"{'Model':<20} {'Avg Time (s)':>14} {'FPS':>8} {'Avg Coverage (%)':>18}")
    print('-'*80)
    for r in all_results:
        print(f"{r['model_name']:<20} {r['aggregate']['avg_inference_time']:>14.3f} {r['aggregate']['fps']:>8.2f} {r['aggregate']['avg_road_coverage']:>18.2f}")

    print(f"\nResults saved to: {results_file}")

    # Create comparison grids
    if len(all_results) > 0:
        print(f"\nCreating comparison grids...")
        create_comparison_grid(image_paths, all_results, output_dir, args.comparison_samples)

    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
