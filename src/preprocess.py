import os
import sys
import glob
import argparse
from typing import Tuple, Optional
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageOps, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

def clean_scan_continuous_tone(
    img: Image.Image,
    t: float = 0.75,
    blur_ksize: int = 45,
    margin_px: int = 25,
    min_dim: int = 1500
) -> Image.Image:
    """
    Step 1: Continuous-Tone Ink Restoration (Section III-A, Eq. 2 from manuscript):
        d = max(0, 1 - I / B_hat)
        g = clip(t / P90(d), 1.0, 6.0)  with t = 0.75

    Flattens paper illumination, removes wide stains and fold shadows (d ≈ 0),
    darkens faint ink by adaptive gain g (up to 6x), and strictly preserves
    continuous grey stroke edges to avoid neural reader degradation (preventing
    the catastrophic 6.6% -> 66.8% CER collapse of Sauvola binarization).
    Adds white margin padding and enlarges low-resolution scans.
    """
    gray = img.convert("L")
    arr = np.array(gray, dtype=np.float32)

    try:
        import cv2
        ksize = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        b_hat = cv2.GaussianBlur(arr, (ksize, ksize), 0)
        b_hat = np.maximum(b_hat, 1.0)

        # Relative darkness d
        d = np.maximum(0.0, 1.0 - (arr / b_hat))

        # Candidate stroke pixels (d > 0.04)
        stroke_pixels = d[d > 0.04]
        if len(stroke_pixels) > 100:
            p90 = float(np.percentile(stroke_pixels, 90))
        else:
            p90 = 0.75

        # Adaptive gain g
        g = float(np.clip(t / max(p90, 1e-4), 1.0, 6.0))

        # Enhanced continuous-tone darkness
        d_restored = np.clip(g * d, 0.0, 1.0)
        out_arr = np.clip(255.0 * (1.0 - d_restored), 0, 255).astype(np.uint8)

        # Enlargement if small (letters under 16px high)
        h, w = out_arr.shape
        if min(h, w) < min_dim:
            scale = min(2.0, float(min_dim) / max(1, min(h, w)))
            if scale > 1.05:
                new_w, new_h = int(round(w * scale)), int(round(h * scale))
                out_arr = cv2.resize(out_arr, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # White margin padding
        if margin_px > 0:
            out_arr = cv2.copyMakeBorder(
                out_arr, margin_px, margin_px, margin_px, margin_px,
                cv2.BORDER_CONSTANT, value=255
            )

        return Image.fromarray(out_arr).convert("RGB")

    except ImportError:
        blur_pil = gray.filter(ImageFilter.GaussianBlur(radius=max(3, blur_ksize // 3)))
        b_hat = np.array(blur_pil, dtype=np.float32)
        b_hat = np.maximum(b_hat, 1.0)

        d = np.maximum(0.0, 1.0 - (arr / b_hat))
        stroke_pixels = d[d > 0.04]
        p90 = float(np.percentile(stroke_pixels, 90)) if len(stroke_pixels) > 100 else 0.75
        g = float(np.clip(t / max(p90, 1e-4), 1.0, 6.0))

        d_restored = np.clip(g * d, 0.0, 1.0)
        out_arr = np.clip(255.0 * (1.0 - d_restored), 0, 255).astype(np.uint8)
        out_img = Image.fromarray(out_arr)

        if margin_px > 0:
            out_img = ImageOps.expand(out_img, border=margin_px, fill=255)

        return out_img.convert("RGB")

def enhance_historical_scan(
    img: Image.Image,
    target_dpi_approx: bool = True
) -> Image.Image:
    """
    Applies multi-stage historical document image preprocessing:
    1. Illumination Normalization / Background Division (removes scanner shadows & paper discoloration)
    2. Dynamic Range Percentile Stretching (restores faint, aged ink)
    3. Unsharp Masking (crispens fine handwriting strokes for vision transformers)
    """
    # Work in RGB and convert to L for luminance calculation
    rgb = img.convert("RGB")
    gray = rgb.convert("L")
    
    # Optional OpenCV fast path
    try:
        import cv2
        cv_img = np.array(gray)
        # Background estimation via morphological dilation/closing
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
        bg = cv2.morphologyEx(cv_img, cv2.MORPH_DILATE, kernel)
        bg = cv2.GaussianBlur(bg, (35, 35), 0)
        
        # Division normalization
        diff = 255 - cv2.absdiff(cv_img, bg)
        norm = cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
        
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(norm)
        
        enhanced_pil = Image.fromarray(enhanced_gray).convert("RGB")
    except ImportError:
        # High-performance NumPy + PIL implementation
        gray_arr = np.array(gray, dtype=np.float32)
        
        # Large radius Gaussian blur estimates the uneven background illumination
        bg_pil = gray.filter(ImageFilter.GaussianBlur(radius=25))
        bg_arr = np.array(bg_pil, dtype=np.float32) + 1e-5
        
        # Flat-field division: divides scan by background illumination
        flat = (gray_arr / bg_arr) * 235.0
        
        # Percentile contrast stretching
        p2, p98 = np.percentile(flat, (1.5, 98.5))
        stretched = np.clip((flat - p2) / (p98 - p2 + 1e-5) * 255.0, 0, 255).astype(np.uint8)
        
        enhanced_pil = Image.fromarray(stretched).convert("RGB")

    # Final touch: mild unsharp masking to enhance fine handwriting pen strokes
    enhanced_pil = enhanced_pil.filter(
        ImageFilter.UnsharpMask(radius=1.2, percent=130, threshold=2)
    )
    
    return enhanced_pil

def enhance_sauvola_scan(
    img: Image.Image,
    window_size: int = 31,
    k: float = 0.20,
    r: float = 128.0
) -> Image.Image:
    """
    Applies adaptive Sauvola thresholding with soft foreground stroke normalization
    to isolate foreground historical handwriting and suppress reverse-side bleed-through.
    """
    try:
        import cv2
        rgb = img.convert("RGB")
        arr = np.array(rgb)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        
        # Estimate background illumination
        bg = cv2.GaussianBlur(gray, (51, 51), 0)
        flat = cv2.divide(gray, bg, scale=255)
        
        # Sauvola local threshold calculation
        mean = cv2.blur(flat.astype(np.float32), (window_size, window_size))
        sq_mean = cv2.blur((flat.astype(np.float32))**2, (window_size, window_size))
        var = np.maximum(0, sq_mean - mean**2)
        std = np.sqrt(var)
        thresh = mean * (1.0 + k * (std / r - 1.0))
        
        # Soft stroke enhancement: pushes foreground to dark, keeps gradient, suppresses bleed-through
        soft = np.where(
            flat < thresh,
            (flat / np.maximum(1e-3, thresh)) * 120.0,
            120.0 + ((flat - thresh) / np.maximum(1e-3, 255.0 - thresh)) * 135.0
        )
        enhanced = np.clip(soft, 0, 255).astype(np.uint8)
        pil_res = Image.fromarray(enhanced).convert("RGB")
        return pil_res.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))
    except Exception as e:
        return enhance_historical_scan(img)

def preprocess_directory(
    dataset_dir: str,
    method: str = "continuous_tone",
    letters: Optional[list] = None,
    overwrite: bool = False
):
    """
    Finds raw scans in dataset_dir and generates enhanced versions in <ldir>/preprocessed/.
    method: 'continuous_tone' (Paper Eq. 2, default), 'clahe', or 'sauvola'
    """
    letter_dirs = sorted(glob.glob(os.path.join(dataset_dir, "letter_*")))
    if letters:
        letter_set = set(letters)
        letter_dirs = [ld for ld in letter_dirs if os.path.basename(ld) in letter_set]

    print(f"[*] Preprocessing scans in {len(letter_dirs)} letter directories using method: '{method}' (overwrite={overwrite})...")
    
    total_processed = 0
    for ldir in letter_dirs:
        letter_id = os.path.basename(ldir)
        raw_images = sorted(glob.glob(os.path.join(ldir, "p*.jpg")) + glob.glob(os.path.join(ldir, "p*.png")))
        raw_images = [img for img in raw_images if not os.path.basename(img).startswith("preprocessed_")]
        
        preproc_dir = os.path.join(ldir, "preprocessed")
        os.makedirs(preproc_dir, exist_ok=True)
        
        enhanced_count = 0
        for img_path in raw_images:
            fname = os.path.basename(img_path)
            out_path = os.path.join(preproc_dir, fname)
            
            # Skip if already preprocessed and not overwriting
            if not overwrite and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                total_processed += 1
                enhanced_count += 1
                continue

            try:
                with Image.open(img_path) as raw_img:
                    if method == "continuous_tone":
                        enhanced = clean_scan_continuous_tone(raw_img)
                    elif method == "sauvola":
                        enhanced = enhance_sauvola_scan(raw_img)
                    else:
                        enhanced = enhance_historical_scan(raw_img)
                    enhanced.save(out_path, quality=95)
                    total_processed += 1
                    enhanced_count += 1
            except Exception as e:
                print(f"    [Warn] Skipping corrupted image {img_path}: {e}")
                
        print(f"  [✓] {letter_id}: Enhanced {enhanced_count}/{len(raw_images)} pages -> {preproc_dir}")

    print(f"\n[✓] Successfully processed {total_processed} total pages.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Historical Document Scan Preprocessing (Step 1 Clean v2)")
    parser.add_argument("dataset_dir", nargs="?", default="/storage/ice1/9/2/stanaz3/felton_dataset",
                        help="Path to felton_dataset directory")
    parser.add_argument("--method", choices=["continuous_tone", "clahe", "sauvola"], default="continuous_tone",
                        help="Preprocessing method (default: continuous_tone from Eq. 2)")
    parser.add_argument("--letters", type=str, default=None,
                        help="Comma-separated letter IDs to process (e.g. letter_080,letter_086,letter_037)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Force overwrite existing preprocessed images")
    args = parser.parse_args()

    target_letters = [l.strip() for l in args.letters.split(",")] if args.letters else None
    preprocess_directory(
        args.dataset_dir,
        method=args.method,
        letters=target_letters,
        overwrite=args.overwrite
    )
