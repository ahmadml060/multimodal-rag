import fitz  # PyMuPDF
import os
import json

os.makedirs('extracted_images', exist_ok=True)

MIN_SIZE_BYTES = 15000  # skip images smaller than ~15KB (likely icons/logos, not real figures)

image_records = []
skipped_count = 0

for pdf_file in sorted(os.listdir('papers')):
    if not pdf_file.endswith('.pdf'):
        continue

    pdf_path = f'papers/{pdf_file}'
    paper_id = pdf_file.replace('.pdf', '')

    try:
        doc = fitz.open(pdf_path)
        image_count = 0

        for page_num in range(min(3, len(doc))):
            page = doc[page_num]
            images = page.get_images(full=True)

            for img_index, img in enumerate(images):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                ext = base_image["ext"]

                if len(image_bytes) < MIN_SIZE_BYTES:
                    skipped_count += 1
                    continue

                filename = f'extracted_images/{paper_id}_p{page_num}_{img_index}.{ext}'
                with open(filename, 'wb') as img_file:
                    img_file.write(image_bytes)

                image_records.append({
                    'paper_id': paper_id,
                    'page': page_num,
                    'filename': filename,
                    'size_bytes': len(image_bytes)
                })
                image_count += 1

        doc.close()
        print(f"Extracted {image_count} images from {paper_id}")

    except Exception as e:
        print(f"Error extracting images from {paper_id}: {e}")

with open('image_metadata.json', 'w') as f:
    json.dump(image_records, f, indent=2)

print(f"\nTotal images kept: {len(image_records)}")
print(f"Total images skipped (too small): {skipped_count}")
print(f"Saved metadata to image_metadata.json")