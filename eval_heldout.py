HELDOUT_QUERIES = [
    # --- POSITIVE QUERIES ---
    {"query": "How does LACUNA inject personally identifiable information into LLMs?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "What paradigm do state-of-the-art unlearning methods typically follow according to the LACUNA paper?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "Why do existing unlearning benchmarks fail to confirm true knowledge erasure from model parameters?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "What happens to unlearning performance when parameter-level localization is successful?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "What specific model bases are used to evaluate 1B and 7B models in the LACUNA testbed?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "How does the LACUNA benchmark evaluate localization precision of unlearning approaches?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "What are the primary risks associated with LLMs memorizing sensitive training data like PII?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "Why is filtering PII from training data and completely retraining a model often infeasible?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "What definitions or groups of unlearning approaches are discussed in the LACUNA background section?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "What is the localized information injection phase in machine unlearning evaluation?", "relevant_papers": ["0000"], "expected_type": "text"},
    {"query": "diagram showing localized information injection, unlearning, and evaluating unlearning with LACUNA", "relevant_papers": ["0000"], "expected_type": "image"},
    {"query": "chart or block diagram illustrating Phase 1 Phase 2 and Phase 3 of LLM unlearning evaluation", "relevant_papers": ["0000"], "expected_type": "image"},

    # --- NEGATIVE (out-of-corpus) QUERIES ---
    {"query": "symptoms of seasonal influenza", "relevant_papers": [], "expected_type": None},
    {"query": "how to change a flat car tire", "relevant_papers": [], "expected_type": None},
    {"query": "income tax filing deadline in Pakistan", "relevant_papers": [], "expected_type": None},
    {"query": "history of the Roman Empire", "relevant_papers": [], "expected_type": None},
    {"query": "chicken biryani recipe", "relevant_papers": [], "expected_type": None},
    
    # --- NEAR-DOMAIN NEGATIVE QUERIES (ML topics not covered by your papers) ---
    {"query": "diffusion models for high resolution text to image generation", "relevant_papers": [], "expected_type": None},
    {"query": "transformer architectures for protein structure prediction and folding", "relevant_papers": [], "expected_type": None},
]
