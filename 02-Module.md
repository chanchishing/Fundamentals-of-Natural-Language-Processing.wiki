# Module 2 Study Notes: Foundations of N-gram Language Modeling

## 1. Introduction to Probabilistic Language Models

Probabilistic language models (or **language models** for short) are the first of the three pillars of modern Natural Language Processing (NLP). At their core, they provide a mathematically sound and powerful way to reason about language by assigning probabilities to sequences of linguistic elements.

### 1.1. Core Concepts and NLP Applications

#### 1.1.1. Definition of a Probabilistic Language Model
A **probabilistic language model** is a system that assigns a probability to a sequence of linguistic elements. These elements can exist at multiple levels of granularity:
* **Characters**: Individual letters or symbols.
* **Tokens**: Subword units or pieces of words.
* **Words**: Individual lexical items (the most common focus in classical models).
* **Phrases, Sentences, or Paragraphs**: Larger linguistic constructs.

Whether we are calculating the probability of a specific sentence occurring in a language, or predicting what word is most likely to follow a given sequence, we are utilizing a language model.

#### 1.1.2. Core NLP Applications
Language models act as the core scoring or generation engines behind nearly all modern NLP applications.

##### 1.1.2.1. Automatic Speech Recognition (ASR)
In ASR, the system processes an audio signal to generate a space of possible discrete candidate word sequences. The language model's role is to score these candidates and select the one with the highest probability as the correct transcription.

Formally, given an input audio signal $x$, the system uses an abstraction function $\text{GEN}(x)$ to propose a set of candidate text sequences. The system then selects the optimal sequence $\hat{w}$ that maximizes the probability:

$$
\hat{w} = \underset{w \in \text{GEN}(x)}{\text{argmax}} P(w)
$$

> **Math Intuition (Argmax)**: 
> If you are not familiar with $\text{argmax}$, think of it as a "selector" rather than a calculator. While the $\max$ function returns the *highest value* itself (e.g., $\max(0.1, 0.8) = 0.8$), $\text{argmax}$ (argument of the maximum) returns the *input label* that produced that highest value (e.g., if $P(\text{"back soonish"}) = 0.8$ and $P(\text{"bassoon dish"}) = 0.1$, then $\text{argmax} P(w) = \text{"back soonish"}$).

##### 1.1.2.2. Machine Translation (MT)
Machine Translation operates similarly to ASR. Given a source text, a generator produces multiple candidate translations in the target language. The language model scores these target-language candidates by assigning a joint probability to each, and the system selects the candidate with the highest probability:

$$
\hat{w} = \underset{w \in \text{GEN}(source)}{\text{argmax}} P(w)
$$


This ensures that the translation is fluent and grammatical in the target language.

##### 1.1.2.3. Classification and Sentiment Analysis (The "Summary Statement" Trick)
In text classification (such as sentiment analysis of customer reviews), we want to determine if a review is positive or negative. However, computing the raw probability of a review $P(\text{review})$ directly does not tell us anything about its emotional polarity. 

To solve this, we can employ a clever **summary statement trick**:
1. We append a positive summary statement (e.g., `"In short our stay was comfortable"`) to the review and compute the probability of the entire combined text.
2. We append a negative summary statement (e.g., `"In short our stay was uncomfortable"`) to the same review and compute its probability.
3. We make the assumption that the summary statement that is semantically consistent with the context will yield a higher joint probability.
4. We compare the two probabilities and select the label corresponding to the higher scoring version:

$$
\text{Sentiment} = \underset{s \in \{\text{positive}, \text{negative}\}}{\text{argmax}} P(\text{Review} \circ \text{Summary}_s)
$$


#### 1.1.3. Auto-regressive Generation
We can also use language models as **generators** by exploiting their ability to predict the next word. The process is called **auto-regressive generation** because the model generates text step-by-step, feeding its own previous outputs back into the context for the next step.

The step-by-step algorithm is as follows:
1. Given an initial context (e.g., a hotel review plus the beginning of a summary prompt: `"In short our stay was"`), the language model outputs a probability distribution over all possible next words in the vocabulary.
2. We randomly sample a word from this distribution (respecting the probabilities; i.e., more probable words have a higher chance of being selected).
3. We append the chosen word to the context.
4. We repeat this process, utilizing the newly expanded context to predict the subsequent word.

Through this iterative feedback loop, the model can generate a long, coherent summary statement that is highly consistent with the original context.

### 1.2. Mathematical Foundations: The Chain Rule

To compute the probability of a sequence of words, we must connect our ability to predict the next single word with our ability to score an entire multi-word sequence.

#### 1.2.1. The Frequentist Dilemma
In probability theory, the **frequentist perspective** estimates the probability of an event by counting how many times it occurs out of all possible trials. For example, if we count sunny days in Boulder, Colorado, we might find it is sunny $300$ out of $365$ days, yielding an estimated probability of sunny weather of:

$$
P(\text{sunny}) = \frac{300}{365} \approx 82\%
$$

However, trying to apply this directly to sentences fails completely:

$$
P(\text{sentence}) = \frac{C(\text{sentence})}{\text{Total number of sentences in the universe}}
$$

This approach is mathematically problematic for two major reasons:
1. **The Numerator is often Zero**: Language is highly creative. New sentences are formulated constantly, and many perfectly natural sentences will have a count of zero in any available corpus simply because they have never been written down before.
2. **The Denominator is Ill-defined**: The set of possible sentences in a language is theoretically infinite. Dividing by infinity or an unknown enormous number yields useless probability estimates.

#### 1.2.2. The Chain Rule of Probability
The **Chain Rule of Probability** resolves this dilemma by allowing us to factor the joint probability of an entire sequence into a product of conditional probabilities.

For any two events $A$ and $B$, the conditional probability of $B$ given $A$ is defined as the ratio of their joint probability to the probability of the evidence $A$:

$$
P(B|A) = \frac{P(A \cap B)}{P(A)}
$$

By multiplying both sides by $P(A)$, we get:

$$
P(A \cap B) = P(A) P(B|A)
$$

If we treat a sequence of words $A$ followed by $B$ as the compound event $A \cap B$, we can write:

$$
P(A, B) = P(A) P(B|A)
$$

By extending this logic inductively to a sequence of $n$ words, $w_1, w_2, \dots, w_n$, we factor the joint probability as:

$$
\begin{alignat*}{4}
&& P(w_1, w_2) &= P(w_1) P(w_2|w_1) && \text{By definition of conditional probability for two events} && \\
&& P(w_1, w_2, w_3) &= P(w_1, w_2) P(w_3|w_1, w_2) && \text{Treating } (w_1, w_2) \text{ as a single compound event} && \\
&& &= P(w_1) P(w_2|w_1) P(w_3|w_1, w_2) && \because P(w_1, w_2) = P(w_1) P(w_2|w_1) && \\
&& P(w_1 \dots w_n) &= P(w_1) P(w_2|w_1) \dots P(w_n|w_1 \dots w_{n-1}) && \text{Extending by induction to length } n && \\
&& &= \prod_{k=1}^n P(w_k|w_1 \dots w_{k-1}) && \text{Written compactly in product notation} && \\
\end{alignat*}
$$


#### 1.2.3. Intuitive Probability of Short Sequences
By decomposing the joint probability of a sentence into a product of conditional probabilities, the complex task of scoring a whole sentence becomes a series of intuitive, transparent word-prediction steps:

Consider the phrase: `"its water is so transparent"`. Using the chain rule, we write:

$$
P(\text{"its water is so transparent"}) = P(\text{"its"}) \times P(\text{"water" | "its"}) \times P(\text{"is" | "its water"}) \times P(\text{"so" | "its water is"}) \times P(\text{"transparent" | "its water is so"})
$$

$$
\begin{alignat*}{4}
&& P(\text{"its water is so transparent"}) &=  & P(\text{"its"})  && \times \\
&&                                         &   & P(\text{"water" | "its"})  && \times \\
&&                                         &   & P(\text{"is" | "its water"}) && \times \\
&&                                         &   & P(\text{"so" | "its water is"}) && \times \\
&&                                         &   & P(\text{"transparent" | "its water is so"}) && \\
\end{alignat*}
$$

Each individual component in this multiplication has a clear, intuitive meaning that we can easily estimate using counts from a text collection (corpus):
* **$P(\text{"its"})$**: The prior probability of seeing the word `"its"`. Think of this like picking a word at random from a giant book. It is simply the fraction of all words in our corpus that are `"its"`.
* **$P(\text{"water" | "its"})$**: The probability of seeing `"water"` given that the previous word was `"its"`. To calculate this, we find all occurrences of `"its"` in our corpus, and then measure what fraction of those are immediately followed by `"water"`.
* **$P(\text{"is" | "its water"})$**: Out of all occurrences of the phrase `"its water"` in the corpus, what fraction are followed by `"is"`?

This factoring grounds our sequence probabilities in simple, physical frequencies of word co-occurrences. However, as we will discuss in the next section, when the context length $n$ grows, we run into a major practical hurdle: **sparsity**.

# Module 2 Study Notes: Foundations of N-gram Language Modeling

## 2. N-Gram Language Models and the Markov Assumption

An **n-gram** is a sequence of $n$ items, typically characters, tokens, or words. In practice, n-gram models are the simplest class of language models and provide a powerful framework for understanding how to capture linguistic structures using statistical counts from corpora.

### 2.1. N-Gram Definition and Notational Conventions

#### 2.1.1. Definition of N-Grams
Formally, we define an **n-gram** as a sequence of linguistic elements of fixed length $n$:
* **Unigram ($n=1$)**: A single word sequence (e.g., `"water"`).
* **Bigram ($n=2$)**: A two-word sequence (e.g., `"the water"` or `"water is"`).
* **Trigram ($n=3$)**: A three-word sequence (e.g., `"the water is"`).

In practical systems, classical word-level n-grams historically range from $n=3$ to $n=7$.

#### 2.1.2. Prefix and Sequence Notation
To represent sequence indices consistently, we adopt the following conventions:
* An entire sequence of words from index $1$ to $n$ is denoted as $w_1, w_2, \dots, w_n$ or compactly as $w_{1:n}$.
* A prefix or history of length $n-1$ is denoted as $w_{1:n-1}$ or equivalently as $w_{<n}$ (representing all elements from $w_1$ up to $w_{n-1}$).
* The variable $N$ is often used to designate the model order (e.g., $N=2$ for a bigram model), meaning the model looks back $N-1$ words into the past.

### 2.2. The Markov Assumption

#### 2.2.1. The Sparsity Bottleneck
If we use the pure Chain Rule, estimating the conditional probability of a word given its entire history, $P(w_n|w_{1:n-1})$, is practically impossible for long contexts. 

For a vocabulary of size $V$:
* There are $V^2$ possible bigrams.
* There are $V^3$ possible trigrams.
* In general, there are $V^n$ possible n-grams.

If $V \approx 30,000$, we have $900$ million possible bigrams and $27$ trillion possible trigrams. Because corpora are finite, counts drop rapidly as $n$ increases, resulting in an enormous number of zero counts for completely natural and plausible sentences.

#### 2.2.2. Mathematical Formulation
To resolve this sparsity bottleneck, we employ the **Markov Assumption** (named after the Russian mathematician Andrey Markov). We assume that the probability of a word depends only on a highly truncated history of the last $N-1$ words, rather than the entire context.

For a general $N$-order model, the conditional probability approximation is:

$$P(w_n|w_{1:n-1}) \approx P(w_n|w_{n-N+1:n-1})$$

* For a **Bigram Model ($N=2$)**, we condition only on the single immediately preceding word:
  $$P(w_n|w_{1:n-1}) \approx P(w_n|w_{n-1})$$
* For a **Trigram Model ($N=3$)**, we condition on the previous two words:
  $$P(w_n|w_{1:n-1}) \approx P(w_n|w_{n-2}, w_{n-1})$$

Using the bigram assumption, the joint probability of an entire sentence factors elegantly as:

$$P(w_{1:n}) \approx \prod_{k=1}^n P(w_k|w_{k-1})$$

#### 2.2.3. Historical Context
In 1913, Andrey Markov conducted the first-ever character-level n-gram language model experiment. He manually analyzed the first 20,000 characters of Aleksandr Pushkin’s novel *Eugene Onegin*, classifying each character as either a vowel ($V$) or a consonant ($C$). He calculated the bigram and trigram conditional probabilities of a vowel following a consonant or another vowel, demonstrating that discrete character transitions in human language are statistically dependent in a chain.

### 2.3. Maximum Likelihood Estimation (MLE) from Corpus Counts

#### 2.3.1. N-Gram Relative Frequencies
To compute these conditional probabilities, we use **Maximum Likelihood Estimation (MLE)**, which derives parameters directly from relative frequencies in a training corpus.

For a bigram, the conditional probability is the ratio of the joint bigram count to the prefix unigram count:

$$P(w_n|w_{n-1}) = \frac{C(w_{n-1} w_n)}{\sum_{w} C(w_{n-1} w)} = \frac{C(w_{n-1} w_n)}{C(w_{n-1})}$$

> **Math Intuition (Why the denominator sums to the unigram count)**:
> Summing the counts of all bigrams that start with $w_{n-1}$ across all possible vocabulary words $w$ must equal the total number of times $w_{n-1}$ appeared overall. For example, every time we see the word `"want"`, it *must* be followed by some word in the vocabulary (including punctuation or end tags). Therefore, adding up $C(\text{"want"} \circ w)$ for all $w$ is exactly equivalent to counting $C(\text{"want"})$ on its own.

In the general case for any n-gram of size $N$, the MLE parameter estimation is calculated as:

$$P(w_n|w_{n-N+1:n-1}) = \frac{C(w_{n-N+1:n-1} w_n)}{C(w_{n-N+1:n-1})}$$

#### 2.3.2. Sentence Boundary Markers
To ensure that our language model defines a mathematically sound probability distribution over sentences of any arbitrary length, we augment our corpus with special structural boundary tokens:
* `<s>`: Represents the start-of-sentence marker.
* `</s>`: Represents the end-of-sentence marker.

For a corpus containing $S$ sentences, we treat `<s>` and `</s>` as standard tokens, inserting exactly $S$ of each into our vocabulary and counts.

For a sentence $W = w_1 w_2 w_3$ modeled as a bigram, we express the joint probability as:

$$P(\text{< s >} w_1 w_2 w_3 \text{ < /s >}) = P(w_1|\text{< s >}) \times P(w_2|w_1) \times P(w_3|w_2) \times P(\text{< /s >}|w_3)$$

The end marker `</s>` is crucial because without it, the sum of probabilities of all sentences of a given length would sum to $1$, creating a separate probability distribution for every possible sentence length rather than a single unified distribution over all sentences.

#### 2.3.3. Case Study: The Berkeley Restaurant Project (BeRP)
The BeRP corpus (collected in the 1990s) consisted of roughly 9,000 spoken-dialogue queries aimed at advising users on eating in Berkeley, California, with a vocabulary $V = 1,446$ words.

##### Bigram Count Matrix (Sample)
| First Word ($w_{n-1}$) | i | want | to | eat | chinese | food | lunch | spend |
|---|---|---|---|---|---|---|---|---|
| **i** | 5 | 827 | 0 | 9 | 0 | 0 | 0 | 2 |
| **want** | 2 | 0 | 608 | 1 | 6 | 6 | 5 | 1 |
| **to** | 2 | 0 | 4 | 686 | 2 | 0 | 6 | 211 |
| **eat** | 0 | 0 | 2 | 0 | 16 | 2 | 42 | 0 |

##### Bigram Probability Matrix (Sample)
By dividing each row cell by the unigram count of the row's word ($C(\text{"i"}) = 2533$, $C(\text{"want"}) = 927$, $C(\text{"to"}) = 2417$, $C(\text{"eat"}) = 746$), we obtain:

| $P(w_n\|w_{n-1})$ | i | want | to | eat | chinese | food | lunch | spend |
|---|---|---|---|---|---|---|---|---|
| **i** | 0.0020 | 0.33 | 0 | 0.0036 | 0 | 0 | 0 | 0.00079 |
| **want** | 0.0022 | 0 | 0.66 | 0.0011 | 0.0065 | 0.0065 | 0.0054 | 0.0011 |
| **to** | 0.00083| 0 | 0.0017 | 0.28 | 0.00083| 0 | 0.0025 | 0.087 |
| **eat** | 0 | 0 | 0.0027 | 0 | 0.021 | 0.0027 | 0.056 | 0 |

##### What Do These Counts Capture?
1. **World Knowledge (Cultural Facts)**: $P(\text{"chinese"}|\text{"want"}) = 0.0065$ vs. $P(\text{"english"}|\text{"want"}) = 0.0011$. People in Berkeley prefer Chinese food to English food by a factor of six.
2. **Syntactic Constraints**: $P(\text{"to"}|\text{"want"}) = 0.66$ and $P(\text{"eat"}|\text{"to"}) = 0.28$ are extremely high because `"want"` expects an infinitive verb phrase headed by `"to"`. Conversely, ungrammatical sequences like $P(\text{"spend"}|\text{"want"}) = 0$.
3. **Dialogue Disfluencies**: Spoken data contains repetitions and restarts like $C(\text{"i i"}) = 5$.


### 2.4. Generation and Generalization

#### 2.4.1. Shannon's Method
Claude Shannon (the father of information theory) proposed a generative visualization technique to understand what a language model "knows" by sampling sequences directly from its probability distribution:
1. We start at the beginning token `<s>`.
2. We look up the probability distribution of words that can follow `<s>` ($P(w|\text{< s >}) $) and randomly sample a word according to its likelihood.
3. Assuming we sampled $w_1$, we then look up the distribution conditioned on $w_1$ ($P(w|w_1) $) and sample $w_2$.
4. We repeat this step-by-step, conditioning each step on our previous generation, until we sample the end marker `</s>`.

#### 2.4.2. Shakespeare Model Experiments
Training models of varying orders on Shakespeare's corpus (884,000 words, $V = 29,066$ words) yields highly contrasting synthetic texts:
* **Unigram**: No context. Words are selected independently.
  > *Example*: `"To him swallowed confess hear both. Which. Of save on trail..."`
* **Bigram**: One-word context. Displays local word-to-word syntax but lacks overall sentence structure.
  > *Example*: `"Why dost stand forth thy canopy, forsooth; he is this palpable hit the King Henry..."`
* **Trigram**: Two-word context. Sounds Shakespearean but lacks global meaning.
  > *Example*: `"Fly, and will rid me these news of price. Therefore the sadness of parting..."`
* **4-Gram**: Three-word context. Sounds excellent, but begins to overfit, outputting entire exact sentences from the training text.
  > *Example*: `"It cannot be but so."` (exact match to *King John*)

#### 2.4.3. The Generalization vs. Overfitting Trade-off
Why does the 4-gram model generate exact quotes? 

The number of possible 4-grams is $V^4 = 7 \times 10^{17}$. Since the Shakespeare corpus is tiny ($884,000$ tokens), we can observe at most $884,000$ starting positions for 4-grams. This means the 4-gram count matrix is phenomenally sparse. 

Once the model generates `"It cannot be"`, there might only be a single word in the entire training corpus that ever followed that trigram. As a result, the model is trapped with a probability of $1.0$ for that single option, forcing it to regurgitate the training data exactly. 

This illustrates the fundamental trade-off: **Higher-order models capture richer syntax and context but suffer from severe overfitting due to count sparsity.**
