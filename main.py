import os
import cv2

from src.scanner import deskew_receipt
from src.classifier import classify_receipt
from src.extractor import extract_total_region


def process_all_receipts(
    raw_dir: str = "data/raw_receipts",
    logos_dir: str = "data/logos",
    template_path: str = "data/templates/toplam.png",
    output_dir: str = "output/arsiv",
    method: str = "SIFT"
) -> None:
    valid_extensions = (".jpg", ".jpeg", ".png")
    files = [f for f in os.listdir(raw_dir) if f.lower().endswith(valid_extensions)]

    if not files:
        print(f"'{raw_dir}' klasöründe işlenecek fiş bulunamadı.")
        return

    print(f"Toplam {len(files)} fiş işleniyor...\n" + "-" * 45)

    for filename in files:
        file_path = os.path.join(raw_dir, filename)
        base_name = os.path.splitext(filename)[0]
        print(f"\nİşleniyor: {filename}")

        # 1. Faz: HoughLinesP ile eğiklik düzeltme
        fixed_img, angle = deskew_receipt(file_path)
        print(f"  [1/3] Eğim düzeltildi: {angle:.2f}°")

        # 2. Faz: SIFT/ORB ile marka tespiti
        brand, match_score = classify_receipt(
            fixed_img,
            logos_dir=logos_dir,
            min_matches=10,
            method=method
        )
        print(f"  [2/3] Marka: {brand} (Eşleşme: {match_score})")

        # Marka adına göre arşiv klasörü oluştur
        brand_dir = os.path.join(output_dir, brand)
        os.makedirs(brand_dir, exist_ok=True)

        # Düzeltilmiş fişi kaydet
        saved_receipt_path = os.path.join(brand_dir, f"{base_name}_duzeltilmis.jpg")
        cv2.imwrite(saved_receipt_path, fixed_img)

        # 3. Faz: matchTemplate ile TOPLAM satırını kırpma
        if os.path.exists(template_path):
            total_crop, tpl_score = extract_total_region(
                fixed_img,
                template_path=template_path,
                threshold=0.60
            )
            if total_crop is not None:
                saved_total_path = os.path.join(brand_dir, f"{base_name}_toplam.jpg")
                cv2.imwrite(saved_total_path, total_crop)
                print(f"  [3/3] Tutar satırı kırpıldı (Skor: {tpl_score:.2f})")
            else:
                print(f"  [3/3] TOPLAM şablonu eşleşmedi (Skor: {tpl_score:.2f})")
        else:
            print(f"  [3/3] Şablon bulunamadı ({template_path}), bu adım atlandı.")

        print(f"  -> Arşivlendi: {brand_dir}/")

    print("\n" + "-" * 45 + "\nTüm fişler başarıyla işlendi.")


if __name__ == "__main__":
    process_all_receipts()