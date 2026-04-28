# Prompt Changes That Improve Recommendation Accuracy

This solution includes two explicit prompt changes to improve recommendation accuracy.

## 1. Preference grounding before recommendation

The model is prompted to first use a structured preference summary that includes:

- liked titles
- disliked titles
- preferred genres
- avoided genres
- desired attributes
- hard constraints

Why this helps:

- it reduces drift from long conversational history
- it makes the model reason over extracted user intent instead of vague context
- it improves personalization consistency across turns

## 2. Candidate-constrained recommendation

The model is instructed to recommend only from the retrieved candidate movies.

Why this helps:

- it reduces hallucinated movie titles
- it keeps the generation grounded in retrieval evidence
- it improves factual consistency and relevance

## Where this appears in the code

- RAG generation prompt:
  `app/services/recommender.py`

- Few-shot prompt:
  `app/services/few_shot.py`

- Multi-agent prompts:
  `app/services/multi_agent.py`
