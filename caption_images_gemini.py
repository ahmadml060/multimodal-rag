import json
import os
import time
from google import genai
from google.genai import types

client = genai.Client()  # reads GEMINI_API_KEY from environment automatically

with open('image_metadata.json', 'r') as f:
    image_records = json.load(f)

print(f"Captioning {len(image_records)} images with Gemini Vision (free tier)...")

captioned_records = []

for i, record in enumerate(image_records):
    filepath = record['filename']
    ext = filepath.split('.')[-1]
    mime_type = f"image/{ext}" if ext != "jpg" else "image/jpeg"

    with open(filepath, 'rb') as img_file:
        image_bytes = img_file.read()

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                "Describe this image from an academic paper in 2-3 sentences. Focus on what kind of figure it is (chart, diagram, photo, plot, etc.) and what data or concept it shows. Be specific and factual."
            ]
        )
        caption = response.text

        captioned_records.append({
            'paper_id': record['paper_id'],
            'page': record['page'],
            'filename': filepath,
            'caption': caption
        })

        print(f"[{i+1}/{len(image_records)}] {filepath}: {caption[:80]}...")

        # Free tier rate limit safety - small pause between requests
        time.sleep(2)

    except Exception as e:
        print(f"[{i+1}/{len(image_records)}] Error captioning {filepath}: {e}")
        time.sleep(2)

with open('image_captions.json', 'w') as f:
    json.dump(captioned_records, f, indent=2)

print(f"\nCaptioned {len(captioned_records)} images")
print(f"Saved to image_captions.json")