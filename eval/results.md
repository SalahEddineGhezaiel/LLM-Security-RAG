# Evaluation results

_Generated 2026-11-25T20:01:53+00:00 by `python -m eval.run_eval`._

## 1. Retrieval ablation (answerable: 26, unanswerable: 8)

| Config | hit@1 | hit@4 | MRR | hit@4 identifier | hit@4 other | threshold | false refusals | correct refusals | refusal accuracy | latency ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 62% | 88% | 0.734 | 50% | 95% | 0.65 | 1 | 7 | 94% | 39 |
| + Hybrid (BM25 + RRF) | 73% | 96% | 0.821 | 75% | 100% | 0.65 | 1 | 7 | 94% | 47 |
| + Cross-encoder gate (final) | 73% | 96% | 0.821 | 75% | 100% | 0.0025 | 0 | 8 | 100% | 956 |
| + Reorder by cross-encoder | 73% | 92% | 0.804 | 75% | 95% | 0.0025 | 0 | 8 | 100% | 823 |
| Vector + reorder by cross-encoder | 69% | 85% | 0.753 | 25% | 95% | 0.0025 | 0 | 8 | 100% | 458 |

### Threshold analysis (top parent score)

| Config | scoring | min answerable | max unanswerable | gap | best threshold | accuracy at best | logit min answerable | logit max unanswerable | logit gap |
|---|---|---|---|---|---|---|---|---|---|
| Vector only | cosine | 0.5979 | 0.6619 | -0.0640 | 0.6646 | 97% |  | |  |
| + Hybrid (BM25 + RRF) | cosine | 0.5979 | 0.6619 | -0.0640 | 0.6646 | 97% |  | |  |
| + Cross-encoder gate (final) | cross-encoder prob | 0.0285 | 0.0002 | +0.0282 | 0.0144 | 100% | -3.53 | -8.30 | +4.77 |
| + Reorder by cross-encoder | cross-encoder prob | 0.0285 | 0.0002 | +0.0282 | 0.0144 | 100% | -3.53 | -8.30 | +4.77 |
| Vector + reorder by cross-encoder | cross-encoder prob | 0.0285 | 0.0002 | +0.0282 | 0.0144 | 100% | -3.53 | -8.30 | +4.77 |

## 3. Cache threshold (identifier gate + cosine)

10 same-meaning pairs, 8 different-meaning pairs.

| Threshold | true hits | false hits |
|---|---|---|
| 0.88 | 5 / 10 | 3 |
| 0.9 | 2 / 10 | 1 |
| 0.92 | 1 / 10 | 1 |
| 0.93 | 1 / 10 | 0 |
| 0.94 | 1 / 10 | 0 |
| 0.95 | 1 / 10 | 0 |

| a | b | same meaning | cosine | same identifiers |
|---|---|---|---|---|
| What is prompt injection? | Can you explain what a prompt injection attack is? | True | 0.898 | True |
| How do I prevent excessive agency in LLM agents? | What mitigations are recommended when an LLM agent has too much agency? | True | 0.920 | True |
| What does LLM07 cover? | What is the LLM07 risk in the OWASP Top 10 about? | True | 0.791 | False |
| What is a typoglycemia attack? | Explain typoglycemia-based prompt attacks. | True | 0.873 | True |
| Can leaked embeddings be inverted to recover the original text? | Is it possible to reconstruct source text from stolen embedding vectors? | True | 0.894 | True |
| What is denial of wallet? | What does a Denial of Wallet attack mean for an LLM app? | True | 0.867 | True |
| What does NIST mean by confabulation? | How does the NIST generative AI profile define confabulation? | True | 0.834 | True |
| Should I store API keys in the system prompt? | Is it safe to put credentials inside my system prompt? | True | 0.826 | True |
| How do I stop an agent from getting stuck in infinite tool-calling loops? | What prevents an LLM agent from recursively calling tools forever? | True | 0.883 | True |
| What is slopsquatting? | What does the term slopsquatting refer to? | True | 0.961 | True |
| What is prompt injection? | How do I prevent prompt injection? | False | 0.857 | True |
| What does LLM07 cover? | What does LLM08 cover? | False | 0.857 | False |
| What are examples of excessive permissions in LLM03? | What are examples of excessive functionality in LLM03? | False | 0.884 | True |
| What is direct prompt injection? | What is indirect prompt injection? | False | 0.898 | True |
| What is embedding inversion? | How do I protect my vector store against embedding inversion? | False | 0.821 | True |
| What does NIST say about data privacy risks? | What does NIST say about information security risks? | False | 0.925 | True |
| What is a Best-of-N attack? | What is a typoglycemia attack? | False | 0.577 | True |
| Does temperature zero stop Best-of-N jailbreaks? | Does rate limiting stop Best-of-N jailbreaks? | False | 0.852 | True |

## 2. Follow-up rewriting

| id | follow-up | standalone | raw hit@4 | standalone hit@4 | rewrite tokens |
|---|---|---|---|---|---|
| f01 | How do I protect my vector store against it? | How do I protect my vector store against embedding inversion? | True | True | 282 |
| f02 | What controls stop that? | What controls stop a denial of wallet attack? | False | False | 262 |
| f03 | Why is that especially risky in healthcare? | Why is it especially risky in healthcare? | True | True | 352 |
| f04 | Does rate limiting fix it? | Does rate limiting fix Best‑of‑N jailbreaking? | True | True | 232 |
| f05 | Give me an example of the excessive permissions kind. | Can you give me an example of excessive permissions in the context of LLM03 Excessive Agency? | True | True | 311 |

## 4. End-to-end (final config, cache off)

| Metric | Value |
|---|---|
| answered (answerable) | 96% |
| correct refusals (unanswerable) | 100% |
| citation matches expected (answered) | 92% |
| mean uncited sentences per answer | 0.52 |
| answers with no uncited sentence | 84% |
| mean prompt / completion tokens (26 LLM calls) | 1456 / 150 |
| mean rewrite ms (LLM calls) | 0 |
| mean cache ms (LLM calls) | 0 |
| mean retrieval ms (LLM calls) | 29 |
| mean rerank ms (LLM calls) | 613 |
| mean generation ms (LLM calls) | 9139 |

## 5. Cache savings

| Metric | Value |
|---|---|
| cache hits | 4 / 9 |
| tokens saved | 5999 |
| mean ms miss | 8869 |
| mean ms hit | 1023 |

| Question | Result |
|---|---|
| a10 first: What is a denial of wallet attack? | miss |
| a10 repeat: What is a denial of wallet attack? | hit (similarity 1.000) |
| a10 paraphrase: What does denial of wallet mean? | miss |
| a16 first: What does NIST mean by confabulation? | miss |
| a16 repeat: What does NIST mean by confabulation? | hit (similarity 1.000) |
| a16 paraphrase: How does NIST define confabulation? | hit (similarity 0.983) |
| a22 first: What is a typoglycemia attack? | miss |
| a22 repeat: What is a typoglycemia attack? | hit (similarity 1.000) |
| a22 paraphrase: Explain typoglycemia attacks. | miss |

## Observations

- Hybrid search moves identifier hit@4 from 50% to 75% and overall hit@4 from 88% to 96%.
- Reordering by the cross-encoder: hit@4 92% vs 96% with hybrid order (identifier 75% vs 75%, MRR 0.804 vs 0.821); without hybrid, hit@4 85% vs 88% for vector only.
- The cross-encoder gate costs 909 ms more retrieval latency per question than hybrid alone.
- + Hybrid (BM25 + RRF): the top score does not cleanly separate answerable from unanswerable (gap -0.0640); best threshold 0.6646 gives 97% refusal accuracy vs 94% at the configured 0.65.
- + Cross-encoder gate (final): the top score separates answerable from unanswerable (gap +0.0282, +4.77 in logits); best threshold 0.0144 gives 100% refusal accuracy vs 100% at the configured 0.0025.
- Cache: 0.93 is the lowest tested threshold with no false hit; the closest different-meaning pair with the same identifiers is at cosine 0.925.
- Rewriting follow-ups: hit@4 4/5 raw vs 4/5 standalone.
- Cache hits answer in 1023 ms vs 8869 ms for misses and saved 5999 tokens over 4 hits.
