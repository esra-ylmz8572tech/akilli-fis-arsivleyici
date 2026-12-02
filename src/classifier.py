import os
import cv2
import numpy as np


def classify_receipt(
    receipt_image: np.ndarray,
    logos_dir: str = "data/logos",
    min_matches: int = 10,
    method: str = "SIFT",
    debug_path: str = None
) -> tuple[str, int]:
    """
    SIFT veya ORB özellik noktalarını kullanarak fiş üzerindeki marka logosunu tespit eder.
    Dönüş: (tespit_edilen_marka_adi, iyi_eslesme_sayisi)
    """
    if not os.path.isdir(logos_dir):
        raise FileNotFoundError(f"Logo klasörü bulunamadı: {logos_dir}")

    # Fiş görüntüsünü gri tona çevir
    receipt_gray = (
        cv2.cvtColor(receipt_image, cv2.COLOR_BGR2GRAY)
        if len(receipt_image.shape) == 3
        else receipt_image
    )

    # Algoritma seçimi (SIFT: yüksek doğruluk, ORB: yüksek hız)
    method = method.upper()
    if method == "SIFT":
        detector = cv2.SIFT_create()
        norm_type = cv2.NORM_L2
    elif method == "ORB":
        detector = cv2.ORB_create(nfeatures=1500)
        norm_type = cv2.NORM_HAMMING
    else:
        raise ValueError("Desteklenmeyen yöntem. 'SIFT' veya 'ORB' seçin.")

    kp_receipt, des_receipt = detector.detectAndCompute(receipt_gray, None)

    if des_receipt is None or len(des_receipt) < 2:
        return "Bilinmeyen", 0

    bf = cv2.BFMatcher(norm_type, crossCheck=False)

    best_brand = "Bilinmeyen"
    best_match_count = 0
    best_debug_data = None

    valid_extensions = (".png", ".jpg", ".jpeg")

    for filename in os.listdir(logos_dir):
        if not filename.lower().endswith(valid_extensions):
            continue

        logo_path = os.path.join(logos_dir, filename)
        logo_gray = cv2.imread(logo_path, cv2.IMREAD_GRAYSCALE)
        if logo_gray is None:
            continue

        kp_logo, des_logo = detector.detectAndCompute(logo_gray, None)
        if des_logo is None or len(des_logo) < 2:
            continue

        # En yakın 2 komşuyu bul (Lowe's Ratio Test için)
        raw_matches = bf.knnMatch(des_logo, des_receipt, k=2)

        good_matches = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        brand_name = os.path.splitext(filename)[0]
        print(f"  -> [{method}] {brand_name}: {len(good_matches)} iyi eşleşme")

        if len(good_matches) >= best_match_count:
            best_match_count = len(good_matches)
            best_brand = brand_name
            best_debug_data = (logo_gray, kp_logo, good_matches)

    # ÖNCE eşleşen noktaları görselleştirip kaydet (skor düşük olsa bile görsel oluşsun)
    if debug_path and best_debug_data is not None:
        os.makedirs(os.path.dirname(debug_path), exist_ok=True)
        logo_gray, kp_logo, good_matches = best_debug_data
        match_vis = cv2.drawMatches(
            logo_gray,
            kp_logo,
            receipt_gray,
            kp_receipt,
            good_matches[:30],  # Görselin sade kalması için en fazla 30 çizgi
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        cv2.imwrite(debug_path, match_vis)

    # SONRA eşik kontrolü yap
    if best_match_count < min_matches:
        return "Bilinmeyen", best_match_count

    return best_brand, best_match_count


if __name__ == "__main__":
    # Faz 1'de düzeltilen fişi kullanarak hızlı test
    test_receipt_path = "output/test_fis_duzeltilmis.jpg"
    receipt = cv2.imread(test_receipt_path)

    if receipt is None:
        print(f"Test fişi bulunamadı: {test_receipt_path}")
        print("Önce 'python src/scanner.py' komutunu çalıştırın.")
    else:
        print("Logolar taranıyor...")
        brand, score = classify_receipt(
            receipt,
            logos_dir="data/logos",
            min_matches=10,
            method="SIFT",  # Hız testi için "ORB" yapabilirsin
            debug_path="output/debug_logo_matches.jpg"
        )
        print(f"\nSonuç -> Marka: {brand} (Eşleşme skoru: {score})")
        print("Eşleşme görseli 'output/debug_logo_matches.jpg' olarak kaydedildi.")