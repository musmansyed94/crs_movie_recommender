# CRS Evaluation Report

## Overview

This project evaluates three LLM-based conversational recommender systems for the movie subset of the LLM-Redial dataset:

1. Hybrid RAG CRS
2. Few-shot CRS
3. Multi-Agent CRS

The report includes:

- retrieval metrics
- qualitative conversation examples
- a short comparison of personalization quality

## Systems Evaluated

### 1. Hybrid RAG CRS

Description:

- Uses hybrid retrieval (`dense + sparse`) to retrieve candidate movies
- Reranks candidates using current intent, retrieval relevance, and user history personalization
- Generates the final recommendation from the retrieved candidate set

### 2. Few-shot CRS

Description:

- Uses in-context prompt examples
- Conditions the model on example preference summaries and recommendation outputs
- Generates a final recommendation using the same learned pattern for the current query

### 3. Multi-Agent CRS

Description:

- Uses the same retrieval layer
- Then applies three LLM roles:
  - Preference Analyst Agent
  - Candidate Selection Agent
  - Final Recommendation Agent

## Prompt Changes That Improved Accuracy

### 1. Preference grounding before recommendation

- The model first uses an explicit preference summary containing likes, dislikes, genres, tone, and constraints.
- This improves recommendation accuracy by reducing drift and making the recommendation step more grounded in user intent.

### 2. Candidate-constrained recommendation

- The model is instructed to recommend only from the retrieved candidate set.
- This improves accuracy by reducing hallucinations and keeping output grounded in retrieval evidence.

## Retrieval Metrics

Run:

```bash
python -m app.evaluation.run
```

Report the following metrics for each system:

| System | Hit Rate@1 | Hit Rate@3 | Hit Rate@5 | Hit Rate@10 | Recall@5 | Recall@10 | MRR |
|--------|------------|------------|------------|-------------|----------|-----------|-----|
| RAG | X.XX | X.XX | X.XX | X.XX | X.XX | X.XX | X.XX |
| Few-shot | X.XX | X.XX | X.XX | X.XX | X.XX | X.XX | X.XX |
| Multi-Agent | X.XX | X.XX | X.XX | X.XX | X.XX | X.XX | X.XX |

## Qualitative Conversation Examples

### Example 1

User query:

```text
I want a darker fantasy movie with strong characters, but not something childish.
```

RAG recommendations:

1. Movie A
2. Movie B
3. Movie C

Few-shot recommendations:

1. Movie A
2. Movie F
3. Movie G

Multi-Agent recommendations:

1. Movie A
2. Movie D
3. Movie E

Discussion:

- The RAG system appears more tightly grounded in retrieved candidates.
- The Few-shot system may follow the example style well but can be less grounded than RAG.
- The Multi-Agent system appears more personalized because it reasons over the user's tone and constraints in multiple steps.

### Example 2

User query:

```text
Recommend a polished classic movie similar to White Christmas.
```

RAG recommendations:

1. Movie A
2. Movie B
3. Movie C

Few-shot recommendations:

1. Movie A
2. Movie F
3. Movie G

Multi-Agent recommendations:

1. Movie A
2. Movie D
3. Movie E

Discussion:

- The RAG system prioritizes high-relevance retrieval matches.
- The Few-shot system often produces natural phrasing and example-aligned responses.
- The Multi-Agent system may produce more natural explanations and slightly stronger conversational personalization.

## Which System Feels More Personalized?

Suggested discussion:

- The Multi-Agent CRS often feels more personalized because separate agents analyze user intent, refine candidate selection, and critique the final answer.
- The RAG CRS is often more grounded and consistent because it is directly constrained by retrieval.
- The Few-shot CRS is a useful lightweight LLM baseline for style transfer and in-context recommendation behavior.
- In practice, the RAG system may perform better on retrieval-style ranking metrics, while the Multi-Agent system may feel better in qualitative conversational evaluation.

## Final Conclusion

Suggested conclusion:

- The Hybrid RAG CRS is stronger for grounded recommendation accuracy and retrieval consistency.
- The Few-shot CRS is a useful lightweight LLM baseline that demonstrates in-context learning for recommendation.
- The Multi-Agent CRS is stronger for conversational reasoning and perceived personalization.
- Together, they demonstrate three distinct LLM-based CRS approaches served through the same FastAPI API.
