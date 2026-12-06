"""Воспроизводимые базовые упражнения по компьютерному зрению (OpenCV)."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_rgb(path: str | Path) -> np.ndarray:
    """Читает BGR-файл OpenCV и явно переводит его в RGB."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Не удалось прочитать изображение: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def as_gray(image_rgb: np.ndarray) -> np.ndarray:
    """Преобразует RGB uint8 в одноканальное серое изображение."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Ожидается RGB-изображение формы (H, W, 3)")
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def hsv_segment(
    image_rgb: np.ndarray,
    lower: tuple[int, int, int] = (35, 40, 40),
    upper: tuple[int, int, int] = (90, 255, 255),
) -> tuple[np.ndarray, np.ndarray]:
    """Маска диапазона HSV и изображение с оставленными пикселями.

    В OpenCV для uint8: H=0..179, S=0..255, V=0..255.
    Диапазон не должен пересекать границу оттенков H=0/179.
    """
    low, high = np.array(lower), np.array(upper)
    if np.any(low < 0) or np.any(high > [179, 255, 255]) or np.any(low > high):
        raise ValueError("Недопустимый диапазон HSV (H: 0..179, S/V: 0..255)")
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, low.astype(np.uint8), high.astype(np.uint8))
    segmented = cv2.bitwise_and(image_rgb, image_rgb, mask=mask)
    return mask, segmented


def median_denoise(image_gray: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Убирает одиночные импульсные шумовые пиксели медианой окна."""
    if kernel < 3 or kernel % 2 == 0:
        raise ValueError("Размер окна должен быть нечётным целым числом >= 3")
    return cv2.medianBlur(image_gray, kernel)


def edge_maps(
    image_gray: np.ndarray, low_threshold: int = 50, high_threshold: int = 150
) -> dict[str, np.ndarray]:
    """Sobel, Laplacian и Canny после умеренного сглаживания.

    Производные считаются во float64: отрицательные значения
    не обрезаются до нуля как при записи в uint8.
    """
    if not (0 <= low_threshold < high_threshold <= 255):
        raise ValueError("Ожидается 0 <= lower < upper <= 255")
    smooth = cv2.GaussianBlur(image_gray, (5, 5), 1.0)
    sx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sx, sy)
    sobel = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    laplacian = cv2.convertScaleAbs(cv2.Laplacian(smooth, cv2.CV_64F))
    canny = cv2.Canny(smooth, low_threshold, high_threshold)
    return {"sobel": sobel, "laplacian": laplacian, "canny": canny}


def threshold_comparison(image_gray: np.ndarray) -> dict[str, Any]:
    """Сопоставляет фиксированный порог, Otsu и адаптивный порог."""
    fixed_value = 100
    _, fixed = cv2.threshold(image_gray, fixed_value, 255, cv2.THRESH_BINARY)
    otsu_value, otsu = cv2.threshold(
        image_gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
    )
    adaptive = cv2.adaptiveThreshold(
        image_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 21, 5
    )
    return {
        "fixed": fixed,
        "otsu": otsu,
        "adaptive": adaptive,
        "fixed_threshold": fixed_value,
        "otsu_threshold": otsu_value,
    }


def match_keypoints(
    first_rgb: np.ndarray,
    second_rgb: np.ndarray,
    method: str = "orb",
    ratio: float = 0.75,
) -> dict[str, Any]:
    """Сопоставляет дескрипторы с ratio test Лоу и проверкой RANSAC.

    ORB: бинарные дескрипторы + Hamming; SIFT: float + L2.
    При недостатке точек корректно возвращает пустой результат.
    """
    if not (0 < ratio < 1):
        raise ValueError("ratio должно находиться в (0, 1)")
    if method == "orb":
        detector, norm = cv2.ORB_create(nfeatures=1500), cv2.NORM_HAMMING
    elif method == "sift":
        if not hasattr(cv2, "SIFT_create"):
            raise RuntimeError("Эта сборка OpenCV не поддерживает SIFT")
        detector, norm = cv2.SIFT_create(), cv2.NORM_L2
    else:
        raise ValueError("method должен быть 'orb' или 'sift'")

    gray1, gray2 = as_gray(first_rgb), as_gray(second_rgb)
    kp1, desc1 = detector.detectAndCompute(gray1, None)
    kp2, desc2 = detector.detectAndCompute(gray2, None)
    good = []
    if desc1 is not None and desc2 is not None and len(desc2) >= 2:
        pairs = cv2.BFMatcher(norm, crossCheck=False).knnMatch(desc1, desc2, k=2)
        good = [m for pair in pairs if len(pair) == 2
                for m, n in [pair] if m.distance < ratio * n.distance]

    homography = None
    inliers = None
    if len(good) >= 4:
        src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = int(mask.ravel().sum())

    preview_bgr = cv2.drawMatches(
        cv2.cvtColor(first_rgb, cv2.COLOR_RGB2BGR), kp1,
        cv2.cvtColor(second_rgb, cv2.COLOR_RGB2BGR), kp2,
        sorted(good, key=lambda m: m.distance)[:35], None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return {
        "preview": cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB),
        "keypoints_first": len(kp1),
        "keypoints_second": len(kp2),
        "good_matches": len(good),
        "ransac_inliers": inliers,
        "homography": homography,
    }


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def run_practice(data_dir: Path, output_dir: Path) -> None:
    """Запускает упражнения на изображениях из practice-1, сохраняет результаты."""
    output_dir.mkdir(parents=True, exist_ok=True)
    giraffe = read_rgb(data_dir / "giraffe1.jpg")
    mask, segment = hsv_segment(giraffe)
    cv2.imwrite(str(output_dir / "01_hsv_mask.png"), mask)
    save_rgb(output_dir / "01_hsv_segment.png", segment)
    print("1. Цветовая сегментация: маска и выделенные пиксели сохранены")

    noisy = as_gray(read_rgb(data_dir / "cameraman_salt_and_pepper.png"))
    denoised = median_denoise(noisy)
    cv2.imwrite(str(output_dir / "02_median.png"), denoised)
    print("2. Медианная фильтрация: результат сохранён")

    sudoku = as_gray(read_rgb(data_dir / "sudoku.png"))
    for name, edges in edge_maps(sudoku).items():
        cv2.imwrite(str(output_dir / f"03_edges_{name}.png"), edges)
    print("3. Границы: Sobel, Laplacian, Canny сохранены")

    thresholds = threshold_comparison(sudoku)
    for name in ("fixed", "otsu", "adaptive"):
        cv2.imwrite(str(output_dir / f"04_threshold_{name}.png"), thresholds[name])
    print(f"4. Бинаризация: порог Otsu = {thresholds['otsu_threshold']:.1f}")

    first = read_rgb(data_dir / "NotreDame1.JPG")
    second = read_rgb(data_dir / "NotreDame2.jpg")
    for method in ("orb", "sift"):
        try:
            result = match_keypoints(first, second, method=method)
        except RuntimeError as exc:
            print(f"5. {method.upper()}: пропущено ({exc})")
            continue
        save_rgb(output_dir / f"05_matches_{method}.png", result["preview"])
        print(f"5. {method.upper()}: {result['good_matches']} хороших совпадений; "
              f"{result['ransac_inliers']} inliers по RANSAC")
    print("Результаты:", output_dir.resolve())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("practice-1"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/basic-cv"))
    args = parser.parse_args()
    run_practice(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
