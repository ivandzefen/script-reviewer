# Short-Form Video Script Evaluation Framework

# 1\. Overview & Script Structure

This framework defines the criteria and metrics used to evaluate short-form video scripts generated from a source text. Each script follows a two-part structure:

* **Hook:** An opening line designed to stop the scroll and capture attention within the first 1–3 seconds.  
* **Supporting Points:** A concise sequence of points that deliver on the hook while distilling the core information from the source text.

# 2\. Evaluation Criteria & Metrics

## A. Content Fidelity & Relevance

**1\. Accuracy**

* **Definition:** How faithfully the script reflects the facts, claims, and meaning of the source text without introducing errors or hallucinations.  
* **Metrics:** Semantic similarity between script points and source text; Natural Language Inference (NLI) entailment scoring; atomic claim extraction and verification (LLM-as-a-Judge); exact-match verification for named entities, dates, and numbers.  
* **Measurement Notes:** Use semantic similarity only as a baseline, as embedding similarity alone misses negation flips, subtle hallucinations, and numerical errors. Always pair it with NLI or claim-level verification.

**2\. Relevance**

* **Definition:** How effectively the script retains the most important ideas from the source text while stripping out filler and low-value details.  
* **Metrics:** Key-point recall (percentage of core source ideas preserved); fluff/redundancy ratio (share of sentences adding new, high-value information); LLM-as-a-Judge salience rating.

## B. Narrative Structure & Engagement

**3\. Hook Effectiveness**

* **Definition:** How effectively the opening grabs viewer attention in the first 1–3 seconds.  
* **Metrics:** Hook length and estimated time-to-hook (target under 10–15 words or \~3 seconds spoken); hook pattern classification (question, bold claim, contrarian take, curiosity gap, pattern interrupt); novelty and specificity score; LLM-as-a-Judge scroll-stop rating.

**4\. Payoff**

* **Definition:** How completely the supporting points deliver on the promise or question established in the hook.  
* **Metrics:** Hook-to-body alignment score; question/promise resolution check (verifying that any question posed in the hook is directly answered); LLM-as-a-Judge satisfaction and payoff rating.

**5\. Flow**

* **Definition:** How smoothly and logically each point connects to the next without abrupt jumps.  
* **Metrics:** Adjacent-point semantic coherence (embedding similarity between consecutive points); transition and discourse-marker smoothness; logical progression score (LLM-as-a-Judge); narrative arc consistency.

**6\. Engagement**

* **Definition:** How well the script sustains viewer curiosity, emotional interest, and momentum from start to finish.  
* **Metrics:** Presence of curiosity gaps or open loops; direct audience address ratio (frequency of "you"/"your"); active-to-passive voice ratio; sentence-length rhythm variance (balancing punchy short lines with explanatory lines); emotional valence and intensity shifts; LLM-as-a-Judge retention score.

**7\. Ending & Loop Strength**

* **Definition:** How cleanly the script concludes, prompts action, or loops seamlessly back into the opening hook.  
* **Metrics:** Presence of a clear wrap-up or call to action (where applicable); seamless loop check (whether the final line flows naturally back into the hook); abruptness check.

## C. Clarity, Speakability & Production Readiness

**8\. Clarity**

* **Definition:** How immediately understandable the script is on a single listen.  
* **Metrics:** Sentence length and word commonality; readability indices (Flesch-Kincaid Grade Level, Dale-Chall); jargon and rare-word density; average syllables per word; spoken-clarity and breath-group length check.  
* **Measurement Notes:** Avoid enforcing strict written grammar rules, which can penalize natural short-form phrasing. Conversational sentence fragments are acceptable when they improve comprehension and punchiness.

**9\. Pacing & Duration Fit**

* **Definition:** Whether the script fits the target short-video runtime without rushing or dragging.  
* **Metrics:** Total word count against target duration (calibrated at \~130–160 words per minute); estimated speaking time; words-per-point balance to flag any single point dominating the runtime.

**10\. Spoken Naturalness (Speakability)**

* **Definition:** How natural the script sounds when read aloud rather than read silently as an essay.  
* **Metrics:** Contraction usage; detection of tongue-twisters or deeply nested clauses; average clause length; LLM-as-a-Judge conversational tone score.

**11\. Visualizability (Show, Don't Tell)**

* **Definition:** How readily the script supports compelling visuals, B-roll, and scene changes.  
* **Metrics:** Word concreteness score (ratio of concrete to abstract nouns and verbs); visual cue and B-roll opportunity density.

# 3\. Metric Implementation Overview

| Criterion | Deterministic / Model-Based Metrics | LLM-as-a-Judge Metrics |
| :---- | :---- | :---- |
| Accuracy | Embedding semantic similarity, NLI entailment scoring, entity/number exact match | Atomic claim extraction and verification |
| Relevance | Key-point recall, fluff/redundancy sentence ratio | Salience vs. filler rating |
| Hook Effectiveness | Word count (\<10–15 words), estimated time-to-hook (\~3s), pattern classifier | Scroll-stop rating, novelty and specificity score |
| Payoff | QA resolution check, hook-to-body semantic alignment | Satisfaction and payoff score |
| Flow | Adjacent-point embedding similarity, discourse-marker presence | Logical progression score, narrative arc consistency |
| Engagement | Audience address ratio ("you"/"your"), active voice ratio, sentence-length variance | Retention and interest rating, curiosity gap presence |
| Ending & Loop Strength | Final-to-first sentence embedding similarity (seamless loop check), CTA detector | Abruptness check, loop naturalness evaluation |
| Clarity | Flesch-Kincaid, Dale-Chall, jargon density, syllables/word, breath-group check | Single-listen comprehension rating |
| Pacing & Duration Fit | Word count (130–160 WPM), estimated run-time, words-per-point balance | Pacing consistency rating |
| Spoken Naturalness | Contraction frequency, clause nesting depth, tongue-twister detection | Conversational tone score, read-aloud naturalness |
| Visualizability | Concrete vs. abstract word ratio, visual cue keyword frequency | B-roll density rating, visual concept alignment |

