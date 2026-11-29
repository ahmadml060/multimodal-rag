# Development set: used to CALIBRATE the abstention threshold.
GOLDEN_QUERIES = [
    {"query": "photo of horses in a field", "relevant_papers": ["0016"], "expected_type": "image"},
    {"query": "photo of a tiger walking through grass", "relevant_papers": ["0007"], "expected_type": "image"},
    {"query": "online safety monitoring for language models", "relevant_papers": ["0002"], "expected_type": "text"},
    {"query": "quantization bit-width calibration-free codebook", "relevant_papers": ["0007"], "expected_type": "text"},
    {"query": "neuron-aware data selection for self-distillation", "relevant_papers": ["0008"], "expected_type": "text"},
    {"query": "quantum computing Pauli operators symplectic inner product", "relevant_papers": ["0010"], "expected_type": "text"},
    {"query": "refusal subspaces and refusal direction in LLMs", "relevant_papers": ["0017"], "expected_type": "text"},
    {"query": "alignment case studies GPT-OSS and Gemini", "relevant_papers": ["0003"], "expected_type": "text"},
    # Negative (out-of-corpus) queries: correct behaviour is to abstain
    {"query": "chocolate cake recipe", "relevant_papers": [], "expected_type": None},
    {"query": "how to bake sourdough bread", "relevant_papers": [], "expected_type": None},
    {"query": "best hotels in Paris", "relevant_papers": [], "expected_type": None},
    {"query": "cricket world cup final score", "relevant_papers": [], "expected_type": None},
]