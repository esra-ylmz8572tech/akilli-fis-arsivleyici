import os
import cv2
import numpy as np


def extract_total_region(
    receipt_image: np.ndarray,
    template_path: str = "data/templates/toplam.png",
    threshold: float = 0.60,
    debug_path: str = None
) -> tuple[np.ndarray | None, float]:
    """
    matchTemplate (TM_CCOEFF_NORMED) kullanarak fişteki 'TOPLAM' şablonunu bulur
    ve ilgili satırı (tutar kısmını da kapsayacak şekilde) kırpar.
    Dönüş: (kirpilmis_tutar_goruntusu, benzerlik_skoru)
    """
    receipt_gray = (
        cv2.cvtColor(receipt_image, cv2.COLOR_BGR2GRAY)
        if len(receipt_image.shape) == 3
        else receipt_image
    )

    template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(f"Şablon dosyası bulunamadı: {template_path}")

    th, tw = template.shape[:2]
    rh, rw = receipt_gray.shape[:2]

    if th > rh or tw > rw:
        raise ValueError("Şablon görüntüsü, fiş görüntüsünden büyük olamaz.")

    # Normalize edilmiş korelasyon katsayısı ile şablon eşleştirme
    result = cv2.matchTemplate(receipt_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    x, y = max_loc

    # Sadece 'TOPLAM' kelimesini değil, sağındaki tutar kısmını da kapsayacak satırı kırp
    pad_y = int(th * 0.6)
    y1 = max(0, y - pad_y)
    y2 = min(rh, y + th + pad_y)
    x1 = max(0, x - 10)
    x2 = rw  # Satırın en sağına (tutarın sonuna) kadar al

    # Debug görselini skor düşük olsa bile çizip kaydet
    if debug_path:
        os.makedirs(os.path.dirname(debug_path), exist_ok=True)
        debug_img = receipt_image.copy()
        cv2.rectangle(debug_img, (x, y), (x + tw, y + th), (255, 0, 0), 2)
        cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            debug_img,
            f"Skor: {max_val:.2f}",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )
        cv2.imwrite(debug_path, debug_img)

    if max_val < threshold:
        return None, float(max_val)

    cropped_region = receipt_image[y1:y2, x1:x2]
    return cropped_region, float(max_val)


if __name__ == "__main__":
    test_receipt_path = "output/test_fis_duzeltilmis.jpg"
    receipt = cv2.imread(test_receipt_path)

    if receipt is None:
        print(f"Test fişi bulunamadı: {test_receipt_path}")
        print("Önce 'python src/scanner.py' komutunu çalıştırın.")
    else:
        try:
            cropped, score = extract_total_region(
                receipt,
                template_path="data/templates/toplam.png",
                threshold=0.60,
                debug_path="output/debug_template_match.jpg"
            )
            if cropped is not None:
                cv2.imwrite("output/test_fis_toplam.jpg", cropped)
                print(f"Eşleşme başarılı! Benzerlik skoru: {score:.2f}")
                print("Kırpılan tutar bölgesi 'output/test_fis_toplam.jpg' olarak kaydedildi.")
            else:
                print(f"Eşik değerinin altında kaldı. En yüksek skor: {score:.2f}")
                print("Kontrol için 'output/debug_template_match.jpg' dosyasına bakabilirsiniz.")
        except (FileNotFoundError, ValueError) as e:
            print(e)