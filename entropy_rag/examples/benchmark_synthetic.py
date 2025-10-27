from entropy_rag.entropy_index import build_index
from entropy_rag.retriever import EntropyBalancedSelector, vanilla_topk

corpus = [f"Nonlinear diffusion improves entropy stability in system {i}." for i in range(50)]
queries = ["explain entropy diffusion", "benefits of nonlinear diffusion"]

idx = build_index(corpus)
selector = EntropyBalancedSelector(idx)

for q in queries:
    v = vanilla_topk(idx, q)
    e = selector.select(q)
    print("\nQuery:", q)
    print("Vanilla:", v[:2])
    print("Entropy-balanced:", e[:2])
