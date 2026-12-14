
# Evidence Retrieval Evaluation Report

## 1. Objective

Evaluate the ability of the semantic search system to retrieve
relevant published fact-check reviews for submitted claims.

## 2. Methodology

The system uses Sentence Transformers with the
all-MiniLM-L6-v2 model to generate embeddings.

Cosine similarity is used to rank fact-check reviews
according to their semantic similarity to a query.

Five test topics were evaluated:
Political, Vaccine, Climate, AI, and Technology.

## 3. Evaluation Results

- Total retrieved results: 14
- Relevant results: 9
- Irrelevant results: 5
- Overall retrieval precision: 0.643
- Overall precision percentage: 64.3%

## 4. Interpretation

The retrieval system identified relevant published fact-checks
for several different topics.

However, some retrieved results were related to the query
without directly addressing it.

## 5. Limitations

- The evaluation used only five test queries.
- Only 14 retrieved results were manually evaluated.
- Relevance labels were assigned through manual judgment.
- Some topics had very few available fact-check records.
- Semantic similarity does not establish factual accuracy.
- Publisher ratings represent the original publishers' assessments.

## 6. Conclusion

The evidence retrieval system demonstrates that semantic search
can help users discover related published fact-check reviews.

The overall precision was 64.3% in this
small exploratory evaluation.

Further testing with more queries and manually reviewed
relevance labels is needed before making broader performance claims.
