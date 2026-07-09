import pdfplumber
import os
from PIL import Image
import json
import logging

logging.getLogger("pdfminer").setLevel(logging.ERROR)


def chunk_text(text, chunk_size=500, overlap=50):
    """Split text into overlapping word-based chunks."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


papers_data = []

for pdf_file in sorted(os.listdir('papers')):
    if not pdf_file.endswith('.pdf'):
        continue

    pdf_path = f'papers/{pdf_file}'
    paper_id = pdf_file.replace('.pdf', '')

    try:
        with pdfplumber.open(pdf_path) as pdf:
            # Extract full text from all pages
            text = '\n'.join([page.extract_text() or '' for page in pdf.pages])

            # Extract images from first 3 pages (usually title + abstract + intro)
            images = []
            for i, page in enumerate(pdf.pages[:3]):
                for img in page.images:
                    images.append({
                        'page': i,
                        'bbox': (img['x0'], img['top'], img['x1'], img['bottom'])
                    })

            chunks = chunk_text(text)

            papers_data.append({
                'id': paper_id,
                'text': text,          # full text, not truncated
                'chunks': chunks,      # list of chunked text for embedding
                'num_chunks': len(chunks),
                'num_images': len(images),
                'num_pages': len(pdf.pages)
            })

            print(f"Extracted: {paper_id} ({len(text)} chars, {len(chunks)} chunks, {len(images)} images)")

    except Exception as e:
        print(f"Error {paper_id}: {e}")

# Save to JSON
with open('papers_metadata.json', 'w') as f:
    json.dump(papers_data, f)

print(f"\nExtracted {len(papers_data)} papers")