import arxiv
import os
from urllib.request import urlretrieve

client = arxiv.Client()
search = arxiv.Search(
    query='cat:cs.LG',
    max_results=20,  # reduced from 500 — prototype first, scale later
    sort_by=arxiv.SortCriterion.SubmittedDate,
    sort_order=arxiv.SortOrder.Descending
)

os.makedirs('papers', exist_ok=True)

for i, paper in enumerate(client.results(search)):
    print(f"Downloading {i+1}: {paper.title}")
    filepath = os.path.join('papers', f'{i:04d}.pdf')
    urlretrieve(paper.pdf_url, filepath)
    if i >= 19:
        break