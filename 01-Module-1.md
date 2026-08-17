# NLP Module 1 Complete Study Guide: Words, Tokens, and Morphology

## Table of Contents
1. [Slide 1: What is a Word? The Complexities of Token Counting](#slide-1-what-is-a-word-the-complexities-of-token-counting)
2. [Slide 2: Linguistic Morphology: Stems, Morphemes, and Processes](#slide-2-linguistic-morphology-stems-morphemes-and-processes)
3. [Slide 3: Morphological Typology & Cross-Linguistic Diversity](#slide-3-morphological-typology--cross-linguistic-diversity)
4. [Slide 4: The Text Normalization Pipeline & The Shakespeare Study](#slide-4-the-text-normalization-pipeline--the-shakespeare-study)
5. [Slide 5: Vocabulary Growth & Out-Of-Vocabulary (OOV) Challenges](#slide-5-vocabulary-growth--out-of-vocabulary-oov-challenges)
6. [Slide 6: Word Segmentation, Sentence Boundaries, & Max Match](#slide-6-word-segmentation-sentence-boundaries--max-match)
7. [Slide 7: Subword Tokenization: The BPE Algorithm](#slide-7-subword-tokenization-the-bpe-algorithm)
8. [Slide 8: BPE Dry Run (Part 1): Training and Learned Merges](#slide-8-bpe-dry-run-part-1-training-and-learned-merges)
9. [Slide 9: BPE Dry Run (Part 2): Tokenizing Unseen Text](#slide-9-bpe-dry-run-part-2-tokenizing-unseen-text)
10. [Slide 10: Subword Tokenization: BPE in Practice & Variations](#slide-10-subword-tokenization-bpe-in-practice--variations)
12. [Slide 11: Pretokenization, SuperBPE, & Multilingual Bias](#slide-11-pretokenization-superbpe--multilingual-bias)

---

## Slide 1: What is a Word? The Complexities of Token Counting

### The Word Boundary Problem
In NLP, defining a "word" is highly complex and task-dependent. Consider this sample sentence:

> **"They picnicked by the pool, then lay back on the grass and looked at the stars."**

* **Whitespace-Delimited Strings:** Counting pure whitespace-separated alphabetic strings yields exactly **15 words**.
* **Punctuation Treatments:** If we count the trailing period `.` as a token (standard in modern LLMs), the count rises to **16 tokens**. Punctuation marks commas, periods, and colons to identify semantic and clause boundaries.
* **Multi-Word Expressions (MWE):** Entities like *"San Francisco"* represent a single semantic concept but contain internal spaces, complicating simple whitespace-delimited counts.
* **Clitics & Contractions:** Words like *"didn't"* or *"I'm"* are orthographically 1 word but grammatically and syntactically represent **2 distinct words** (*did* + *not*, *I* + *am*).

### Key Vocabulary & Formal Metrics
* **Word Type (Unique Entry):** A unique dictionary, lexicon, or vocabulary entry. Represented as $V$. The total size of the vocabulary is the cardinality $|V|$.
* **Word Token / Instance (Total Count):** An individual running instance of a word type in a text. The total count of tokens in a corpus is denoted as $N$.
  * *Example:* In the picnic sentence, ignoring punctuation, there are $N = 16$ word instances (tokens) but only $|V| = 14$ word types (since *"the"* and *"and"* are repeated).
* **Spoken Language Disfluencies:** Conversational utterances introduce elements that complicate standard word counts:
  * **Fragments:** Broken-off words (e.g., *"main-"*).
  * **Fillers / Filled Pauses:** Words like *"uh"* and *"um"*.
* **Cognitive Value of Fillers:** In Automatic Speech Recognition (ASR), fillers are not merely noise; they provide critical predictive cues signaling clauses, pauses, restarts, or speaker identity. (Clark and Fox Tree, 2002 showed that *"uh"* and *"um"* have distinct cognitive meanings).

---

## Slide 2: Linguistic Morphology: Stems, Morphemes, and Processes

### 1. Inflectional Morphology
* **Core Definition:** Combines stems and affixes where the resulting word retains the same syntactic word class (part of speech) and has a transparently, systematically related semantic meaning.
  * *Examples:* *walk* $\rightarrow$ *walked* / *walking* (all verbs), *cat* $\rightarrow$ *cats* (all nouns). The difference is purely grammatical (tense, aspect, number).
* **English Simplicity:** English inflectional morphology is extremely sparse, relying heavily on word order to convey meaning. Nouns only mark plural ($-s$) and possessive ($'s$). Verbs only have 12 morphological inflections for tense and aspect (e.g., progressive $-ing$, past $-ed$).
* **High-Frequency Irregulars:** English contains frequent irregular forms that defy systematic rules and must be handled as special cases:
  * *Plurals:* *mouse* $\rightarrow$ *mice*, *goose* $\rightarrow$ *geese*, *ox* $\rightarrow$ *oxen*.
  * *Verb Tenses:* *eat* $\rightarrow$ *ate* / *eaten* (no *"eated"*), *cut* $\rightarrow$ *cut* / *cut* (no *"cuted"*).

### 2. Derivational Morphology
* **Core Definition:** Alters the word class (part of speech), core lexical meaning, or syntactic argument structure of the stem.
  * *Example:* Noun *care* + derivational suffix $-ful$ (Adjective: *careful*) + derivational suffix $-ly$ (Adverb: *carefully*).
* **Quasi-Systematicity:** Derivational processes appear rule-like but feature rampant exceptions, arbitrary restrictions, and semantic gaps.
  * *Example:* *clue* $\rightarrow$ *clueless* is widely accepted, but *clue* $\rightarrow$ *clueful* is non-standard.
* **Idiosyncratic Drift & Lexicalization:** Derivational combinations become "lexicalized" (stored directly as independent entries in the human mental lexicon) and undergo independent semantic drift over time.
  * *Example:* An automotive *"transmission"* carries technical meanings far beyond the literal compositional sum of *transmit* + $-tion$.
* **Sequential Chain Example:** 
  $$\text{compute (Verb)} \rightarrow 	\text{computer (Noun)} \rightarrow 	\text{computerize (Verb)} \rightarrow 	\text{computerization (Noun)}$$

> **Null Morphemes ($arnothing$) & Zero Derivation**
> Some morphemes convey grammatical meaning without any phonological or orthographic form. For example, the English singular noun *cat* contrasts with plural *cats* and is morphologically analyzed as having a null singular morpheme $[cat + arnothing]$. 
> **Zero Derivation** occurs when a word shifts grammatical class without any overt suffix, such as the noun *Google* shifting to the verb *to Google*. Computational morphological analyzers must detect these zero elements to correctly model syntax.

---

## Slide 3: Morphological Typology & Cross-Linguistic Diversity

### Dimensions of Typology
* **Morphemes per Word (Synthesis spectrum):** Languages span a wide spectrum based on word density:
  * **Analytic / Isolating:** Near 1:1 ratio of morpheme-to-word (e.g., Vietnamese at 1.06, Yoruba at 1.09, English at 1.68).
  * **Synthetic & Polysynthetic:** High morpheme-to-word ratio (e.g., Swahili at 2.55, Turkish at 2.86, Inuit/Greenlandic at 3.72). Polysynthetic languages pack entire clauses into single words.
    * *Example (Koryak):* `"t-@-nk'e-mejN-@-jetem@-nni-k"` translates to *"I sewed a lot of yurt covers in the middle of a night."*
* **Boundary Segmentability:**
  * **Agglutinating:** Feature clean concatenative boundaries where affixes glue onto stems (e.g., Turkish *dayanamıyorum* $\rightarrow$ *dayan-a-m-ıyor-um*).
  * **Fusional:** Blur boundaries, fusing multiple grammatical features into a single unsegmentable morph (e.g., Russian nouns, English irregulars like *geese*, *rang*).

### Non-Prototypical Morphemes & Failures
* **Semitic Root & Pattern:** Non-contiguous consonant roots combine with vowel templates. 
  * *Example (Hebrew):* Root $[k-t-b]$ ('write') + vowel pattern $[CaCaC]$ = *katav* ('wrote'). This non-linear morphotactics defies simple left-to-right tokenization.
* **Infixation:** Affixes are inserted directly *inside* the root.
  * *Example (Lakhota):* Root *mani* ('walks') becomes *ma-wa-ni* ('I walk') when split by the subject agreement marker $-wa-$.
* **Tonal Morphemes:** Grammatical meaning is conveyed purely via relative pitch shifts.
  * *Example (Lango):* Verb 'to stop' uses perfective low tone (*agi'k.o*) vs. habitual falling tone (*agi'k.o*).
* **Cumulative Exponence (Fusion):** A single morpheme conflates multiple syntactic properties.
  * *Example:* The English suffix $-s$ in *"reads"* simultaneously marks both *3rd person singular subject* and *present tense*.
* **Tokenizer Failures:** Most standard NLP algorithms and commercial systems were designed with English (low-morphology, isolating) in mind. Consequently, simple word-list and word-boundary assumptions utterly fail to generalize to synthetic and polysynthetic languages.

---

## Slide 4: The Text Normalization Pipeline & The Shakespeare Study

### 1. Normalization Pipeline & Zipf's Law
* **Pipeline Steps:** Raw Text $\rightarrow$ Sentence Segmentation $\rightarrow$ Word Tokenization $\rightarrow$ Format Normalization (lowercase, spelling correction, accent/diacritic removal). This preprocessing is critical for downstream applications, evaluations, and combining distinct text resources.
* **Zipf's Law (Long Tail):** Word frequencies are highly skewed and follow a power-law distribution:
  $$f(R) \propto R^{-\alpha}$$
  A tiny set of short function words (like *the*, *and*, *to*, *of*) appear with massive frequency, whereas the vast majority of words appear extremely rarely (singletons).
* **Singletons in Shakespeare:** Out of Shakespeare's lowercased vocabulary of 23,000 unique word types, **over 22,000 words occur only once**! This extreme long tail is both a core statistical property of natural language and a major sparsity challenge for machine learning models.

### 2. Shakespeare Vocabulary Case Study
Using simple Unix command-line tools to examine Shakespeare's vocabulary demonstrates the limits of naive whitespace tokenizers:
* **Total Running Tokens ($N$):** Shakespeare's complete works contain approximately $N \approx 880,000$ running word instances.
* **Naive Vocabulary Size ($|V|$):** Using a simple whitespace and punctuation strip yields a case-sensitive vocabulary of $|V| \approx 29,000$ unique word types.
* **Lowercased Vocabulary Size:** Converting all words to lowercase merges capitalized forms, dropping unique types to $|V| \approx 23,000$. This illustrates that capitalization splits identical lemmas into multiple types.
* **Morphological Redundancy:** These counts still overrepresent Shakespeare's base vocabulary because morphological variants are treated as separate types (e.g., *abandon* / *abandoned*, *abate* / *abated* are treated as independent types).
* **Punctuation Suffix Artifacts:** Naive tokenizers that simply strip punctuation (e.g., removing apostrophes in *didn't* $\rightarrow$ *didnt*, *Jane's* $\rightarrow$ *janes*) leave isolated, high-frequency suffix remnants like *'s'* and *'d'* as meaningless, high-frequency noise in the vocabulary.

---

## Slide 5: Vocabulary Growth & Out-Of-Vocabulary (OOV) Challenges

### 1. English Corpora Size Comparison

| Corpus Source | Tokens<br> ($N$) | Vocabulary<br> ($\|V\|$) | Characteristics |
| --- | --- | --- | --- |
| **Switchboard (Spoken)** | 2.4 Million | ~20,000 types | Spoken vocabulary is highly constrained. Native speakers use only a small subset of their lexical repertoire in daily speech. |
| **Common Crawl (Web)** | 600 Billion | Massive count | Diverse web-scraped content containing immense variety and noise. |
| **Google N-grams (Books)** | 1 Trillion | 13 Million types | Heavily inflated by OCR errors, numbers, misspellings, proper nouns, foreign words, and markup. |

---

### 2. Heaps' Law & Math Intuition

Heaps' Law (also known as Herdan's Law) models vocabulary growth:

$$|V| = k N^\beta$$

#### Parameter Definition
* $k$ and $\beta$ are positive constants.
* $0 < \beta < 1$. Typical values for $\eta$ range from $0.44$ to $0.56$.
* *Intuition:* The vocabulary size of a text grows slightly faster than the square root of its token length.

```
Vocabulary Size |V|
  ^
  |                                 / Heaps' Law: |V| = k N^beta (beta ~ 0.5)
  |                             _.-'
  |                         _.-'
  |                     _.-'
  |                 _.-'  <- Growth slows down (open-class content words)
  |             _.-'
  |         _.-'
  |     _.-' <- Steep linear growth at start (beta ~ 1.0, function words)
  |  _.-'
  +--------------------------------------------------------> Token Count N
```

#### Biphasic Slope Growth (AP-Math Intuition)
* **Initial Phase ($\eta pprox 1.0$):** At the beginning of a corpus, we see a nearly linear relationship. We are rapidly encountering both core grammatical function words (which are highly frequent and limited in number) and initial content words.
* **Secondary Phase ($\beta pprox 0.5$):** Once the core closed-class function words have mostly appeared, vocabulary growth slows to a sublinear power curve. Only open-class content words (like names, technical terms, and new verbs) continue to appear.
* **The OOV Problem:** Because sublinear growth never flattens out completely (the derivative is always positive, $\dfrac{d|V|}{dN} > 0$), no fixed-size vocabulary can ever eliminate Out-Of-Vocabulary (OOV) items. Machine learning models deployed in the wild will constantly encounter unknown words, necessitating subword-level algorithms.

---

## Slide 6: Word Segmentation, Sentence Boundaries, & Max Match

### 1. Sentence Segmentation (English)
* **Punctuation as Boundaries:** Written English relies on punctuation marks (`.`, `!`, `?`) to indicate sentence boundaries. While question and exclamation marks are relatively unambiguous, the period is highly complex.
* **The Period Ambiguity:** A period `.` can simultaneously function as a word-internal abbreviation marker (e.g., *Dr.*, *Inc.*, *S&P 500*) and/or a sentence-ending boundary marker.
* **Naive Rule Failures:** A simple tokenizer that splits at every period followed by a space will incorrectly fragment sentences. In the Wall Street Journal phrase *“...the S&P 500 index. It rose...”*, a naive approach would split *S&P 500* across two separate sentences.
* **Modern Pipeline Resolution:** State-of-the-art NLP pipelines utilize machine learning classifiers (e.g., Kiss & Strunk unsupervised boundary detection) and complex regular expressions combined with extensive abbreviation dictionaries to classify whether a period represents a boundary or a word-internal token.

### 2. Non-Spaced Languages & Max Match
* **Spacing Variation:** Languages like Chinese, Japanese, and Thai do not use orthographic whitespace to delimit word boundaries. Characters run continuously, leaving word isolation up to the reader.
* **Max Match Algorithm (Greedy Segmentation):** A simple greedy segmentation baseline using a longest-prefix heuristic. It scans backwards to find the longest matching word in a dictionary, emits it, advances the pointer past the match, and repeats. If no word matches, it emits the first character and advances by one.

> **Max Match Greedy Examples:**
> * **✔ Success on English:** `"thecatinthe"` segments correctly into `"the"`, `"cat"`, `"in"`, `"the"`.
> * **✘ Failure on English:** `"thetable..."` greedily matches `"theta"` (if in the dictionary), leaving `"ble..."` $\rightarrow$ triggers a cascade of errors.
> * **✔ Chinese Utility:** Chinese characters represent individual morphemes, making character-by-character fallback highly effective. While Max Match is not optimal for alphabetic languages, it is heavily utilized as a baseline and as a component in modern subword tokenizers (e.g., Google's WordPiece algorithm).

---

## Slide 7: Subword Tokenization: The BPE Algorithm

### 1. Why Subwords? The Vocabulary Strategy
* **Fixed Vocabulary Dilemma:** Machine learning models use a fixed-size vocabulary (e.g., 50K in GPT-2, 128K in Llama 3) to constrain memory and computational costs. However, natural text always introduces Out-of-Vocabulary (OOV) items like rare words, typos, and proper names.
* **The Subword Solution:** Instead of treating entire words as atomic dictionary items, we decompose rare or unseen words into sequences of frequent subword pieces (or tokens) that *do* exist in the vocabulary.
* **Zero Unknown Tokens:** In subword schemes, the base vocabulary includes all characters. Therefore, any unknown word can be broken down into a sequence of known subwords, or in the worst-case, individual letters, eliminating the OOV problem completely.
  * *Example:* If the tokenizer has seen *low*, *new*, and *newer*, but not *lower*, it can segment *lower* successfully into *low* and *er*.
* **Morpheme Approximations:** By dynamically splitting text based on corpus frequency, subword tokenization discovers meaning-bearing units (like prefixes *re-*, suffixes *-er*, *-ing*) that serve as statistical approximations of linguistic morphemes.

### 2. Byte-Pair Encoding (BPE) Training Loop
BPE is an empirical, data-driven tokenizer (originally a compression method by Gage 1994, applied to NLP by Sennrich et al., 2016) that lets corpus statistics define the exact entries in the vocabulary.

> **BPE Learner Recurrence:**
> 1. **Initialize:** $V \leftarrow \{	\text{all unique characters or bytes in training corpus } C\}$
> 2. **Preprocess:** Split corpus $C$ into space-separated characters; append an end-of-word marker (e.g., `_` or `</w>`).
> 3. **Loop $k$ times (Merges):**
>    * Find the most frequent adjacent pair $(t_L, t_R)$ in $C$.
>    * Merge into a new token: $t_{	\text{new}} \leftarrow t_L + t_R$
>    * Update: $V \leftarrow V \cup \{t_{	\text{new}}\}$; replace all instances of $(t_L, t_R)$ in $C$ with $t_{	\text{new}}$.

* **Final Vocabulary Size:** After $k$ merge iterations, the final vocabulary consists of the initial character set plus the $k$ newly learned symbols, totaling $|V_{	ext{initial}}| + k$ tokens.
* **Greedy Tokenization:** To tokenize a test sentence, we split it into characters and apply the learned merges greedily in the **exact order they were learned during training**. Corpus counts or frequencies in the test text are completely ignored.

---

## Slide 8: BPE Dry Run (Part 1): Training and Learned Merges

### 1. The 18-Word Training Corpus
For example runs the Byte-Pair Encoding (BPE) training process on a small, synthetic corpus of 18 words to demonstrate merge discovery empirically, usiing $k=8$.

```
low_low_low_low_low_lowest_lowest_newer_newer_newer_newer_newer_newer_wider_wider_new_new_
```
* **Raw Word Type Counts:** The training corpus contains five specific word types with their respective frequencies, split into space-separated characters:
  * 5 instances of **low** $\rightarrow$ `l o w _`
  * 2 instances of **lowest** $\rightarrow$ `l o w e s t _`
  * 6 instances of **newer** $\rightarrow$ `n e w e r _`
  * 3 instances of **new** $\rightarrow$ `w i d e r _`
  * 2 instances of **low** $\rightarrow$ `n e w _`
* **End-Of-Word Marker:** An underscore `_` is appended to mark boundaries before splitting into character tokens. This preserves word boundaries during subword extraction and prevents illegal merges across words.
* **The initial vocabulary** is _, e, l, n, o, r, s, t, w, d, i 


### 2. Byte-Pair Encoding Learner Iterations
* **Base Vocabulary ($V_0$):** Starts with 11 unique base character tokens plus the end-of-word suffix marker: `V_0 = {_, e, l, n, o, r, s, t, w, d, i}` (counting the unique characters in the raw text).

> **Learned Merges (in order of discovery):**
> 1. `e + r` $\rightarrow$ `er` (the pair `e` `r` occurs a total of 9 times in *newer* and *wider* , making it the most frequent adjacent pair). It is the first the most frequent adjacent pair discovered, add `er` to the vocabulary 
>>  `V_1 = {_, e, l, n, o, r, s, t, w, d, i, er}` 
>>  * 5 instances of **low** $\rightarrow$ `l o w _`
>>  * 2 instances of **lowest** $\rightarrow$ `l o w e s t _`
>>  * 6 instances of **newer** $\rightarrow$ `n e w er _`
>>  * 3 instances of **new** $\rightarrow$ `w i d er _`
>>  * 2 instances of **low** $\rightarrow$ `n e w _`
> 2. `er + _` $\rightarrow$ `er_` (the pair `er` `_` occurs a total of 9 times, making it the most frequent adjacent pair). It is the 2nd most frequent adjacent pair discovered, add `er_` to the vocabulary 
>>  `V_2 = {_, e, l, n, o, r, s, t, w, d, i, er, er_}` 
>>  * 5 instances of **low** $\rightarrow$ `l o w _`
>>  * 2 instances of **lowest** $\rightarrow$ `l o w e s t _`
>>  * 6 instances of **newer** $\rightarrow$ `n e w er_`
>>  * 3 instances of **new** $\rightarrow$ `w i d er_`
>>  * 2 instances of **low** $\rightarrow$ `n e w _`
> 3. `n + e` $\rightarrow$ `ne` (the pair `n` `e` occurs a total of 8 times, making it the most frequent adjacent pair). It is the 3rd most frequent adjacent pair discovered, add `ne_` to the vocabulary 
>>  `V_3 = {_, e, l, n, o, r, s, t, w, d, i, er, er_, ne}` 
>>  * 5 instances of **low** $\rightarrow$ `l o w _`
>>  * 2 instances of **lowest** $\rightarrow$ `l o w e s t _`
>>  * 6 instances of **newer** $\rightarrow$ `ne w er_`
>>  * 3 instances of **new** $\rightarrow$ `w i d er_`
>>  * 2 instances of **low** $\rightarrow$ `ne w _`
> Continue, the next 5 merges (as we set $k=8$):
> 4. merge `ne + w` `V_4 = {_, e, l, n, o, r, s, t, w, d, i, er, er_, ne, new}` 
> 5. merge `l + o`  `V_5 = {_, e, l, n, o, r, s, t, w, d, i, er, er_, ne, new, lo}` 
> 6. merge `lo + w` `V_6 = {_, e, l, n, o, r, s, t, w, d, i, er, er_, ne, new, lo, low}` 
> 7. merge `new + er_` `V_7 = {_, e, l, n, o, r, s, t, w, d, i, er, er_, ne, new, lo, low, newer_}` 
> 8. merge `low + _` `V_8 = {_, e, l, n, o, r, s, t, w, d, i, er, er_, ne, new, lo, low, newer_, low_}`  

* **Induced Subword Vocabulary:** After 8 iterations of merging, the vocabulary expands from the base 11 characters to include 8 new learned symbols, represented as:
  
$$V_8 = \\{\\_, e, l, n, o, r, s, t, w, d, i, er, er_, ne, new, lo, low, newer\\_, low\\_ \\}$$


* **Total Vocabulary Size:** Exactly 19 tokens ($|V| = 19$). We are now ready to apply these learned rules to tokenize novel, unseen test text.

---

## Slide 9: BPE Dry Run (Part 2): Tokenizing Unseen Text

### 1. Tokenizing 'lower' (Out-Of-Vocabulary)
* **OOV Challenge:** The word *"lower"* is out-of-vocabulary because it was never seen as a full word during training. To tokenize it, we split it into characters and apply merges in their training discovery order.

> **Stepwise Greedy Merge Execution Trace:**
> * **Initial Sequence (Preprocess):** `[l, o, w, e, r, _]`
> * **Step 1:** Rule 1 (`e + r` $\rightarrow$ `er`) is the earliest learned merge rule that is applicable.
>   * *Sequence becomes:* `[l, o, w, er, _]`
> * **Step 2:** Rule 2 (`er + _` $\rightarrow$ `er_`) is the next applicable rule from the training order.
>   * *Sequence becomes:* `[l, o, w, er_]`
> * **Step 3:** Rule 6 (`l + o` $\rightarrow$ `lo`) is the next applicable rule.
>   * *Sequence becomes:* `[lo, w, er_]`
> * **Step 4:** Rule 7 (`lo + w` $\rightarrow$ `low`) is the final applicable rule in our training priority.
>   * *Sequence becomes:* `[low, er_]`

* **Final Token Output:** The sequence resolves to `['low', 'er_']`. The encoder halts because no other learned merges (such as `ne`, `new`, `newer_`, or `se`) are applicable.

### 2. Critical Insights on Generalization
* **Morphological Alignment:** BPE splits *"lower"* into `['low', 'er_']`. This correlates perfectly with the linguistic morphemes: the root stem *"low"* and the comparative suffix *"-er_"*. It proves BPE models linguistic structure empirically without explicit grammatical rules.
* **Zero Unknown (OOV) Tokens:** Since the base vocabulary contains all unique characters, any unseen or rare word can always be decomposed into known tokens (or individual letters in the worst-case), completely eliminating OOV failures.
* **Frequency Independence in Encoding:** When tokenizing new text, the frequencies of character sequences in that new text are completely ignored. The encoder operates purely on the fixed priority list of rules derived during training.

---

## Slide 10: Subword Tokenization: BPE in Practice & Variations

### 1. Byte-Level BPE & Industrial Practice
* **Character to Byte-Level:** Standard character-level BPE is inefficient for multilingual models as it must track thousands of distinct characters (e.g., CJKV, Devanagari). Modern tokenizers (like GPT-2, GPT-4, Llama) operate directly on individual bytes of UTF-8 encoded text.
* **Initial Vocabulary Guarantee:** Because any Unicode character encodes to UTF-8 as a sequence of 1 to 4 bytes, and there are only 256 possible byte values, the initial base vocabulary of byte-level BPE is tiny: exactly 256 bytes plus optional special tokens.
* **Zero Unknown Bytes:** Since every string can be decomposed into bytes, there are mathematically zero unknown characters or Out-of-Vocabulary (OOV) tokens. GPT-2 initialized with 257 tokens and learned 50,000 merges, resulting in a 50,257-size vocabulary.
* **Tokenization Oddities:** Empirical merges can lead to odd splits. For example, GPT-2 splits the unknown name *“Kilauea”* into 4 subwords, separates possessives (*“world's”* $\rightarrow$ *“world”* + *“'s”*), and segments *“volcanoes”* into *“volcan”* and *“o's”* (rather than root+suffix).

### 2. Tokenization Heuristics & Vocabulary Sizes
* **BPE vs. WordPiece vs. Unigram (ULM):** BPE uses raw frequency of adjacent pairs as its merge heuristic, which can merge coincidental pairs. WordPiece uses Mutual Information (MI) instead, while Unigram uses probabilistic pruning.

> **WordPiece Mutual Information Formula:**

>>$$ \text{Mutual Information}(X, Y) = \frac{\text{Frequency}(X, Y)}{\text{Frequency}(X) \times \text{Frequency}(Y)} $$

> By dividing the joint frequency by the product of individual frequencies, WordPiece prioritizes pairs that appear together far more often than would be predicted by random chance, avoiding merging high-frequency coincidental symbols.



* **Encoding Differences:** BPE segments test text by applying learned merges greedily in their discovery order. WordPiece, on the other hand, ignores merges entirely and uses the **Max Match** (longest match) algorithm to segment text into vocabulary entries.
* **Vocabulary Size Trade-offs:** Smaller vocabularies have a lower memory footprint (fewer embedding parameters) but cause text to split into more tokens, inflating sequence length. Large vocabularies (e.g., Llama 3 at 128K, Gemma at 250K) keep sequences short and efficient.
* **Sequence Quadratic Cost:** Because Transformer self-attention complexity scales **quadratically**  ($\mathcal{O}(N^2)$ ) with sequence length $N$, longer token sequences significantly increase computational costs during training and inference, and increase API costs.



---

## Slide 11: Pretokenization, SuperBPE, & Multilingual Bias

### 1. Pretokenization & Multi-Word Merges
* **Word Boundary Enforcement:** Standard BPE operates only inside words and does not merge across word boundaries. To enforce this, a pretokenization stage segments raw text by space and punctuation using regular expressions before BPE runs.
* **GPT-2 Regex Pretokenizer:** The influential GPT-2 pretokenizer splits contractions, letters, numbers, and punctuation before BPE merges:
  ```python
  # Regex compiled using the 'regex' library to split on contractions, letters, numbers, and punctuation
  pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
  ```
* **Leading Spaces:** Due to the ` ?` space prefix, leading spaces are bound directly into word tokens (e.g. *' dogs'*), making whitespace part of the subword token itself.
* **The SuperBPE Frontier:** BPE plateaus early because it cannot merge across word boundaries. SuperBPE and BoundlessBPE solve this by disabling pretokenization in a second training stage, allowing merges across spaces to form "superwords" (e.g. *“By the way”*). This improves encoding efficiency (bytes-per-token) and reduces inference sequences by 27-33%.

### 2. The Multilingual Token Bias
* **English Dominance:** Multilingual tokenizers are trained on web-scraped data heavily dominated by English (~90%+). Thus, the learned vocabulary slots are consumed almost entirely by English words and morphemes, underrepresenting other languages.
* **Spanish Over-Segmentation:** While standard English words are single tokens (*'juice'*, *'ginger'*), Spanish translations are fragmented into tiny pieces (*hondo* $\rightarrow$ *h* + *ondo*, *jugo* $\rightarrow$ *j* + *ugo*, *nuez* $\rightarrow$ *n* + *uez*, *jengibre* $\rightarrow$ *j* + *eng* + *ib* + *re*).

> **Spanish Recipe Case Study Token Counts:**
> * **English Sentence (14 words):** 18 tokens total ($\approx 1.2$ tokens per word)
>   * *In a deep bowl, mix the orange juice with the sugar, ginger, and nutmeg.*
> * **Spanish Sentence (16 words):** 33 tokens total ($\approx 2.1$ tokens per word)
>   * *En un recipiente hondo, mezclar el jugo de naranja con el azúcar, jengibre, y nuez moscada.*
> * Low-resource languages suffer even worse, often splitting words into individual characters.

* **Downstream Degradation:** Severe over-segmentation results in poor semantic representations of meaning, exhausts the model's effective context window 2-3x faster, and inflates training and inference costs for non-English speakers.

