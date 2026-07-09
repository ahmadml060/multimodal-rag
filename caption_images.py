import json
import os
import base64
import anthropic

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from environment

with open('image_metadata.json', 'r') as f:
    image_records = json.load(f)

print(f"Captioning {len(image_records)} images with Claude Vision...")

captioned_records = []

for i, record in enumerate(image_records):
    filepath = record['filename']
    ext = filepath.split('.')[-1]
    media_type = f"image/{ext}" if ext != "jpg" else "image/jpeg"

    with open(filepath, 'rb') as img_file:
        image_data = base64.standard_b64encode(img_file.read()).decode('utf-8')

    try:
        response = client.messages.create(
            model="claude-sonnet-5",
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_data
                            }
                        },
                        {
                            "type": "text",
                            "text": "Describe this image from an academic paper in 2-3 sentences. Focus on what kind of figure it is (chart, diagram, photo, plot, etc.) and what data or concept it shows. Be specific and factual."
                        }
                    ]
                }
            ]
        )
        caption = response.content[0].text

        captioned_records.append({
            'paper_id': record['paper_id'],
            'page': record['page'],
            'filename': filepath,
            'caption': caption
        })

        print(f"[{i+1}/{len(image_records)}] {filepath}: {caption[:80]}...")

    except Exception as e:
        print(f"[{i+1}/{len(image_records)}] Error captioning {filepath}: {e}")

with open('image_captions.json', 'w') as f:
    json.dump(captioned_records, f, indent=2)

print(f"\nCaptioned {len(captioned_records)} images")
print(f"Saved to image_captions.json")