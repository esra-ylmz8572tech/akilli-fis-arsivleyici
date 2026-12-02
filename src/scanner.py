import cv2
import numpy as np


def detect_skew_angle(image: np.ndarray, debug_path: str = None) -> float:
    """
    HoughLinesP kullanarak görüntüdeki baskın eğim açısını (derece cinsinden) bulur.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)

    # Olasılıksal Hough Dönüşümü (HoughLinesP) ile çizgi tespiti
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
        # Çizginin açısını derece cinsinden hesapla (-180 ile 180 arası)
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))

        # Dikey çizgileri (-90 veya +90 civarı) yatay referansa normalize et
        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90

        # Aşırı sapmaları (köşegen gürültüleri) filtrele
        if -35 <= angle <= 35:
            angles.append(angle)
            if debug_img is not None:
                cv2.line(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    if debug_img is not None and debug_path:
        cv2.imwrite(debug_path, debug_img)

    if not angles:
        return 0.0

    # Gürültüden etkilenmemek için ortalama yerine ortanca (median) açıyı al
    return float(np.median(angles))


def deskew_receipt(image_path: str, debug_lines_path: str = None) -> tuple[np.ndarray, float]:
    """
    Fiş görüntüsünü okur, eğim açısını tespit eder ve döndürerek düzeltir.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {image_path}")

    angle = detect_skew_angle(image, debug_path=debug_lines_path)

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)

    # Döndürme matrisini oluştur ve köşelerin kesilmemesi için yeni boyutu hesapla
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    # Arka planı koyu gri/siyah yerine temiz beyaz tonla doldur
    rotated = cv2.warpAffine(
        image,
        M,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )

    return rotated, angle


if __name__ == "__main__":
    # Hızlı test bloğu
    sample_path = "data/raw_receipts/test_fis.jpg"
    try:
        fixed_img, detected_angle = deskew_receipt(
            sample_path,
            debug_lines_path="output/debug_hough_lines.jpg"
        )
        cv2.imwrite("output/test_fis_duzeltilmis.jpg", fixed_img)
        print(f"Tespit edilen eğim açısı: {detected_angle:.2f} derece")
        print("Çıktılar 'output/' klasörüne kaydedildi.")
    except FileNotFoundError as e:
        print(e)