-- Run only through python -m app.migrate, after validating both source sets.

UPDATE public.pdf_embeddings p
SET chunk_text = s.body
FROM pg_temp.verified_pdf s
WHERE p.doc_id = 1 AND p.chunk_index = s.idx AND p.page_no = s.page
  AND p.chunk_text IS NULL;

UPDATE public.transcript_embeddings t
SET chunk_text = s.chunk_text, original_chunk_id = s.original_chunk_id
FROM public.transcript_embeddings s
WHERE t.doc_id = 2 AND s.doc_id = 3
  AND t.chunk_index = s.chunk_index AND t.emb_model = s.emb_model
  AND t.embedding = s.embedding
  AND abs(t.start_time - s.start_time) <= 0.001
  AND abs(t.end_time - s.end_time) <= 0.001
  AND (t.chunk_text IS NULL OR t.original_chunk_id IS NULL);
