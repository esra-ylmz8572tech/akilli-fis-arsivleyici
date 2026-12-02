import cv2
import numpy as np


def detect_skew_angle(image: np.ndarray, debug_path: str = None) -> float:
    """
    HoughLinesP kullanarak görüntüdeki baskın eğim açısını (derece cinsinden) bulur.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=100,
        maxLineGap=20
    )

    if lines is None:
        return 0.0

    angles = []
    debug_img = image.copy() if debug_path else None

    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90

        if -45 <= angle <= 45:
            angles.append(angle)
            if debug_img is not None:
                cv2.line(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if debug_img is not None and debug_path:
        cv2.imwrite(debug_path, debug_img)

    if not angles:
        return 0.0

    return float(np.median(angles))


def enhance_receipt(image: np.ndarray, scanner_mode: bool = False) -> np.ndarray:
    """
    Gölge/ışık dengesizliğini giderir ve yazıları keskinleştirir.
    scanner_mode=True verilirse siyah-beyaz tarayıcı görünümü uygular.
    """
    # 1. LAB renk uzayında sadece parlaklık (L) kanalına CLAHE uygula (renkleri bozmaz)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    contrast_img = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    # 2. Unsharp Masking ile yazıları keskinleştir
    gaussian_blur = cv2.GaussianBlur(contrast_img, (0, 0), sigmaX=2.0)
    sharpened = cv2.addWeighted(contrast_img, 1.5, gaussian_blur, -0.5, 0)

    if not scanner_mode:
        return sharpened

    # 3. İsteğe bağlı siyah-beyaz belge tarama efekti
    gray = cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    scanned = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10
    )
    return cv2.cvtColor(scanned, cv2.COLOR_GRAY2BGR)


def deskew_receipt(
    image_path: str,
    debug_lines_path: str = None,
    enhance: bool = True,
    scanner_mode: bool = False
) -> tuple[np.ndarray, float]:
    """
    Fiş görüntüsünü okur, eğim açısını düzeltir ve isteğe bağlı olarak netleştirir.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {image_path}")

    angle = detect_skew_angle(image, debug_path=debug_lines_path)

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)

    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    rotated = cv2.warpAffine(
        image,
        M,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    if enhance:
        rotated = enhance_receipt(rotated, scanner_mode=scanner_mode)

    return rotated, angle


if __name__ == "__main__":
    sample_path = "data/raw_receipts/test_fis.jpg"
    try:
        fixed_img, detected_angle = deskew_receipt(
            sample_path,
            debug_lines_path="output/debug_hough_lines.jpg",
            enhance=True,
            scanner_mode=False  # Tam siyah-beyaz belge görünümü için True yapabilirsin
        )
        cv2.imwrite("output/test_fis_duzeltilmis.jpg", fixed_img)
        print(f"Tespit edilen eğim açısı: {detected_angle:.2f} derece")
        print("Netleştirilmiş çıktı 'output/test_fis_duzeltilmis.jpg' olarak kaydedildi.")
    except FileNotFoundError as e:
        print(e)