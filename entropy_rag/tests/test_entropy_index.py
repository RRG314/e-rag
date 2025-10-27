from entropy_rag.entropy_index import build_index
docs=[f'Doc {i}' for i in range(10)]
idx=build_index(docs)
print('Topics:',len(idx.topics))
