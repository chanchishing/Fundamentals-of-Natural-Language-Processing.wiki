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
P(\text{sunny}) = \dfrac{300}{365} \approx 82\%
$$

However, trying to apply this directly to sentences fails completely:

$$
P(\text{sentence}) = \dfrac{C(\text{sentence})}{\text{Total number of sentences in the universe}}
$$

This approach is mathematically problematic for two major reasons:
1. **The Numerator is often Zero**: Language is highly creative. New sentences are formulated constantly, and many perfectly natural sentences will have a count of zero in any available corpus simply because they have never been written down before.
2. **The Denominator is Ill-defined**: The set of possible sentences in a language is theoretically infinite. Dividing by infinity or an unknown enormous number yields useless probability estimates.

#### 1.2.2. The Chain Rule of Probability
The **Chain Rule of Probability** resolves this dilemma by allowing us to factor the joint probability of an entire sequence into a product of conditional probabilities.

For any two events $A$ and $B$, the conditional probability of $B$ given $A$ is defined as the ratio of their joint probability to the probability of the evidence $A$:

$$
P(B|A) = \dfrac{P(A \cap B)}{P(A)}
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

$$P(w_n|w_{n-1}) = \dfrac{C(w_{n-1} w_n)}{\sum_{w} C(w_{n-1} w)} = \dfrac{C(w_{n-1} w_n)}{C(w_{n-1})}$$

> **Math Intuition (Why the denominator sums to the unigram count)**:
> Summing the counts of all bigrams that start with $w_{n-1}$ across all possible vocabulary words $w$ must equal the total number of times $w_{n-1}$ appeared overall. For example, every time we see the word `"want"`, it *must* be followed by some word in the vocabulary (including punctuation or end tags). Therefore, adding up $C(\text{"want"} \circ w)$ for all $w$ is exactly equivalent to counting $C(\text{"want"})$ on its own.

In the general case for any n-gram of size $N$, the MLE parameter estimation is calculated as:

$$P(w_n|w_{n-N+1:n-1}) = \dfrac{C(w_{n-N+1:n-1} w_n)}{C(w_{n-N+1:n-1})}$$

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

# Module 2 Study Notes: Foundations of N-gram Language Modeling

## 3. Overcoming Sparsity: Smoothing, Interpolation, and Backoff

Even with enormous text collections, count-based language models are severely limited by data sparsity. In this section, we explore why this sparsity occurs and study the classic mathematical techniques used to address it.


### 3.1. The Challenge of Data Sparsity

#### 3.1.1. Consequences of Zero Counts
A major consequence of the creative nature of human language is that any finite training corpus will be missing perfectly acceptable word sequences. For instance, a corpus may contain the words `“ruby”` and `“slippers”` but never the phrase `“ruby slippers”`. This results in **unseen sequences** (or **zeros**).

These zeros have two major destructive consequences:
1. **Severe Underestimation**: If a sequence never occurs in the training data, the model assigns it a probability of $0$. This is highly unrealistic for plausible sequences and severely limits the diversity and coverage of applications like machine translation or speech recognition. In auto-regressive generation, a probability of $0$ means the model can never emit those sequences, leading to overfitting of the training set.
2. **Evaluation Failure**: When evaluating a model on a withheld test set, if even a single word in context has a probability of $0$, the joint probability of the entire test set becomes $0$. Because perplexity is defined as the inverse probability of the test set, we would have to divide by zero, making it impossible to compute perplexity or cross-entropy.

#### 3.1.2. Zipf's Law
Natural language distributions exhibit a long-tail behavior. There is a small number of events with very high frequencies that dominate the distribution, accompanied by a massive number of events with low frequencies—especially **singletons** (events that occur only once).

This phenomenon is formalized by **Zipf's Law**. Roughly stated:
> The frequency of an item ($f$) is inversely proportional to its rank ($r$) in a rank-frequency distribution:
> $$f \propto \dfrac{1}{r}$$
> Thus, if the most frequent word occurs with frequency $C$, the $1000\text{th}$ most frequent word is expected to occur with a frequency of approximately $\dfrac{C}{1000}$.

Because of Zipf's Law, even if we increase our corpus size to trillions of words, we will always have an enormous number of unseen N-grams, many singletons, and only a tiny subset of N-grams with highly reliable counts.

#### 3.1.3. Wildlife Biology Analogy (The Fish-Catching Problem)
To build intuition for how to estimate probabilities for rare or unseen events, we can look to a classic problem in wildlife biology: **species estimation**.

> **The Fish-Catching Scenario**:\
> Imagine you are fishing in a lake and have caught $18$ fish belonging to $6$ different species:
> * $10$ Trout
> * $3$ Bass
> * $2$ Salmon
> * $1$ Perch
> * $1$ Catfish
> * $1$ Eel
>
> If you are waiting for your next bite, you might ask: *How likely is it that the next fish will be an eel?*\
> Using a simple Maximum Likelihood Estimate (MLE), you would say:
> $$P(\text{Eel}) = \dfrac{1}{18} \approx 5.6\%$$
> 
> Now ask a harder question: *How likely is it that the next fish will be a species you haven't seen yet, like a carp?*\
> The MLE says $P(\text{unseen}) = \dfrac{0}{18} = 0$, which we intuitively know is wrong.
>
> **How can we estimate the probability of unseen species?**
> * **Option A (Singleton Ratio)**: In our sample, $3$ out of our $6$ species were singletons (Perch, Catfish, Eel). This suggests a $\dfrac{3}{18} \approx 17\%$ chance that the next fish caught is a new species.
> * **Option B (First-Catch Ratio)**: Out of the $18$ catch events, there were $6$ instances where we caught a species for the first time. This suggests a $\dfrac{6}{18} = \dfrac{1}{3} \approx 33\%$ chance of seeing a new species.
>
> Regardless of the exact ratio we choose, **the probability of seeing a new species is definitely greater than zero**. But if we allocate, say, $17\%$ of our probability mass to unseen species, our old estimate of $\dfrac{1}{18}$ for the eel is no longer valid. We must **steal** some probability mass from the seen species to make room for the unseen ones. This is the fundamental intuition of **smoothing** or **discounting**.


### 3.2. Discounting and Additive Smoothing

#### 3.2.1. Laplace (Add-One) Smoothing
The simplest approach to smoothing is to add $1$ to all N-gram counts before normalizing them into probabilities, effectively converting all zeros into ones.

##### 3.2.1.1. Unigram Formulation
For a vocabulary of size $V$ and a corpus of $N$ total tokens, the unsmoothed MLE probability of a word $w_i$ with count $c_i$ is:
$$P_{\text{MLE}}(w_i) = \dfrac{c_i}{N}$$

By adding $1$ to every count in the vocabulary, the effective corpus size increases by $V$. To ensure the probabilities sum to $1$, we adjust the denominator:
$$P_{\text{Laplace}}(w_i) = \dfrac{c_i + 1}{N + V}$$

##### 3.2.1.2. Bigram Formulation
Similarly, for bigrams, we add $1$ to the count of every possible bigram. Since there are $V$ possible words that can follow any prefix $w_{n-1}$, we must add $V$ to the denominator:
$$P_{\text{Laplace}}(w_n|w_{n-1}) = \dfrac{C(w_{n-1} w_n) + 1}{C(w_{n-1}) + V}$$

##### 3.2.1.3. Reconstituted (Adjusted) Counts $C^*$
To understand how severely Laplace smoothing alters our original counts, we can compute an **adjusted count** $C^*$. This represents the count that, if divided by the original unsmoothed denominator, yields the Laplace probability.

We derive this adjusted count using the following steps:

$$\begin{alignat*}{4}
&& P_{\text{Laplace}}(w_n|w_{n-1}) &= \dfrac{C(w_{n-1}w_n) + 1}{C(w_{n-1}) + V} && \text{By definition of Laplace bigram probability} && \\
&& \dfrac{C^\*(w_{n-1}w_n)}{C(w_{n-1})} &= \dfrac{C(w_{n-1}w_n) + 1}{C(w_{n-1}) + V} && \text{Equating to the adjusted count formulation} && \\
&& C^\*(w_{n-1}w_n) &= \dfrac{[C(w_{n-1}w_n) + 1] \times C(w_{n-1})}{C(w_{n-1}) + V} && \text{Multiplying both sides by } C(w_{n-1}) \text{} && \\
\end{alignat*}
$$

> **The Problem with Laplace Smoothing**:\
> While mathematically elegant, Laplace smoothing is **extremely destructive** for language data.\
> In the Berkeley Restaurant Project (where $V = 1446$), the count of the highly frequent bigram `"want to"` drops from its original count of $608$ to a reconstituted count of $238$. This represents a massive reduction in probability ($0.66 \to 0.26$).\
> This occurs because Laplace smoothing adds a total of $V \times V$ counts to the bigram table, moving an enormous fraction of the probability mass from solid, reliable counts to millions of unseen zeros.

#### 3.2.2. Add-k Smoothing
To mitigate the heavy-handed nature of Laplace smoothing, we can add a fractional count $k$ (where $0 < k < 1$, such as $0.5$ or $0.01$) instead of $1$:
$$P_{\text{Add-k}}(w_n|w_{n-1}) = \dfrac{C(w_{n-1}w_n) + k}{C(w_{n-1}) + kV}$$

We can optimize the hyperparameter $k$ by testing different values on a development set. However, even with an optimized $k$, additive smoothing still performs poorly for language modeling because it yields inappropriate discounts and high count variances.

#### 3.2.3. Empirical Discounting (Absolute Discounting)
Instead of adding counts to everything, **Absolute Discounting** subtracts a small constant discount $D$ (where $0 < D < 1$) from all observed non-zero counts. This is based on the idea that we have slightly overestimated the probabilities of our observed events.

##### 3.2.3.1. Finding the Optimal Discount $D$ Empirically
To determine the ideal value for $D$, we can run a simple empirical experiment:
1. **Split the Corpus**: Divide your training corpus in half.
2. **Bin the Bigrams in the First Half**: Group the bigrams in the first half into frequency bins (e.g., all bigram types that occurred exactly $1$ time, exactly $2$ times, etc.).
3. **Measure in the Second Half**: Look up those same bigram types in the second half of the corpus and measure how many times they occur.
4. **Calculate the Average**: For each bin, calculate the average count of its bigrams in the second half. 

> **Math Intuition (Averaging over Fixed Halves)**:\
> Since both halves of the corpus are fixed, the "average" is not calculated over multiple parallel universes or randomized samples. Instead, it is an average **across a set of different bigram types** of the same frequency.\
> For example, if there are exactly $1,000$ unique bigram types that occurred exactly $2$ times in the first half (e.g., `"eat Chinese"`, `"spend lunch"`, etc.), we locate these same $1,000$ bigrams in the second half. Since the second half is a different text sample, some of these bigrams will occur $0$ times, some $1$ time, some $2$ times, and some maybe $5$ times. We sum their counts in the second half and divide by $1,000$ to find the average.

In an empirical test yielded a highly consistent trend:

| Bigram Count in 1st Half ($c$) | Average Count in 2nd Half ($c^*$) | Practical Interpretation |
| :--- | :--- | :--- |
| **0** (Unseen) | **Very small, but $>0$** | Some bigrams unseen in the first half do appear in the second half. |
| **1** (Singletons) | **0.44** | Bigrams seen only once are highly unstable; many disappear in the second half. |
| **2** (Doubletons) | **1.25** | Bigrams seen twice occur about $1.25$ times on average in the second half. |
| **3** (Tripletons) | **2.24** | Bigrams seen three times occur about $2.24$ times on average in the second half. |
| **4** (Quadrupletons) | **3.24** | Bigrams seen four times occur about $3.24$ times on average in the second half. |

Comparing these bins reveals that **subtracting a constant discount $D = 0.75$ from each non-zero count** provides an excellent empirical fit to the real-world counts in the second half:
* For singletons ($c = 1$): $1 - 0.75 = 0.25$ (empirically $0.44$).
* For doubletons ($c = 2$): $2 - 0.75 = 1.25$ (empirically exactly $1.25$!).
* For tripletons ($c = 3$): $3 - 0.75 = 2.25$ (empirically $2.24$).

##### 3.2.3.2. Probability Formulation for Absolute Discounting
For any bigram $w_{n-1}w_n$ that has been **observed** in the training corpus (i.e., its count is greater than zero), the discounted probability is formulated as:

$$P_{\text{discount}}(w_n | w_{n-1}) = \dfrac{C(w_{n-1} w_n) - D}{C(w_{n-1})} \quad \text{for } C(w_{n-1} w_n) > 0$$

Where $D$ is our empirical discount constant (typically $0.75$).

##### 3.2.3.3. Why the Denominator Does Not Need Adjustment: The "Pie-Shaving" Analogy
You might wonder why we do not need to adjust or inflate the denominator $C(w_{n-1})$ in absolute discounting, unlike the $C(w_{n-1}) + kV$ term in the Add-k method. We can understand this using the **"Pie-Shaving" Analogy**:

* **Add-k Smoothing (The Inflatable Pie)**: In Add-k, we try to give a small slice of probability mass to *every single word* in our vocabulary, even those we have never seen. Because we do not take anything away from our existing slices, we must bake a much larger pie. The denominator must be inflated to $C(w_{n-1}) + kV$. This inflation severely and unfairly shrinks our highly confident, frequent slices (like `"want to"`).
* **Absolute Discounting (The Fixed Pie with Shaved Crumbs)**: In absolute discounting, **the pie remains exactly the same size**. The denominator is kept as the original count $C(w_{n-1})$. Instead of inflating the pie, we take a knife and shave a tiny, uniform sliver $D$ off of each *observed* slice. We collect all these shaved-off "crumbs" into a leftover pile. The total amount of probability mass in our leftover pile is:
  $$\text{Leftover Mass} = \dfrac{N_{\text{observed}} \times D}{C(w_{n-1})}$$
  We then distribute this leftover pile exclusively among the *unseen* words. Because we never changed the overall size of the pie, the sum of the shaved observed slices plus the redistributed leftover mass naturally adds up to exactly $1.0$. No denominator adjustment is required because the subtraction itself made room for the unseen events!


### 3.3. Backoff and Interpolation

If we encounter an unseen trigram $w_{n-2}w_{n-1}w_n$, how should we distribute the reserved probability mass? We can look to the N-gram hierarchy: if we don't have counts for the trigram, we can use the bigram $w_{n-1}w_n$. If that is also unseen, we can fall back to the unigram $w_n$.

#### 3.3.1. Katz Backoff
In a **Backoff** model, we use an either-or approach:
* If the higher-order N-gram has a non-zero count, we use its discounted probability.
* If the count is zero, we "back off" to the lower-order model.

To maintain a proper probability distribution that sums to $1$, we must scale the lower-order backoff probabilities using a normalizing factor $\alpha$:

$$
P_{\text{Katz}}(w_n|w_{n-2}w_{n-1}) = \begin{cases} P^\*(w_n|w_{n-2}w_{n-1}) & \text{if } C(w_{n-2}w_{n-1}w_n) > 0 \\
                                                    \\ 
                                                    \alpha(w_{n-2:n-1}) P_{\text{Katz}}(w_n|w_{n-1}) & \text{otherwise} \\
                                      \end{cases}
$$

##### 3.3.1.1. Decoding the Asterisk ($P^*$)
The asterisk in $P^*(w_n|w_{n-2}w_{n-1})$ represents a **discounted (shaved-off) probability**. 
A raw MLE probability is defined as:

$$P_{\text{MLE}}(w_n|w_{n-2}w_{n-1}) = \dfrac{C(w_{n-2}w_{n-1}w_n)}{C(w_{n-2}w_{n-1})}$$

By contrast, the discounted probability $P^\*$ uses a shaved-off count $C^\*$ derived from a discounting scheme (such as Good-Turing or Absolute Discounting):

$$P^\*(w_n|w_{n-2}w_{n-1}) = \dfrac{C^\*(w_{n-2}w_{n-1}w_n)}{C(w_{n-2}w_{n-1})} \quad \text{where } C^\* < C$$

Because we have subtracted mass from every observed term, the sum of these probabilities over all seen words is strictly less than $1.0$:

$$\sum_{w \in \text{seen}} P^*(w|w_{n-2}w_{n-1}) < 1.0$$

The remaining, unallocated probability mass is exactly what we use to feed the unseen words when backing off.

##### 3.3.1.2. The Scaling Function $\alpha$
The term $\alpha(w_{n-2:n-1})$ is **not a global constant**. It is a **scaling function conditioned on the history**, meaning a unique $\alpha$ value must be calculated for every unique bigram context (history) $h = w_{n-2}w_{n-1}$ in the corpus.

To find $\alpha(h)$, we make sure that the total probability we distribute to the unseen words is exactly equal to the "leftover mass" we shaved off from our seen words.

Let's define the leftover mass $\beta(h)$ for a history $h$:

$$\beta(h) = 1.0 - \sum_{w \in \text{seen}} P^\*(w|h)$$

We distribute this leftover mass to the unseen words, but we want to scale their lower-order backoff probabilities $P_{\text{Katz}}(w|w_{n-1})$ proportionally. Thus, we require:

$$\sum_{w \in \text{unseen}} \alpha(h) P_{\text{Katz}}(w|w_{n-1}) = \beta(h)$$

Since $\alpha(h)$ is constant with respect to the summation over $w$, we pull it out and solve for it:

$$\alpha(h) = \dfrac{\beta(h)}{\sum\limits_{w \in \text{unseen}} P_{\text{Katz}}(w|w_{n-1})} = \dfrac{1.0 - \sum\limits_{w \in \text{seen}} P^\*(w|w_{n-2}w_{n-1})}{\sum_\limits{w \in \text{unseen}} P_{\text{Katz}}(w|w_{n-1})}$$


##### 3.3.1.3. Recursive Dependency of Backoff
Calculating $\alpha(h)$ is highly complex because of its **recursive dependency**:
* To calculate the denominator $\sum\limits_{w \in \text{unseen}} P_{\text{Katz}}(w|w_{n-1})$, we must compute the backoff probabilities of these unseen words.
* If a bigram $w_{n-1}w$ is itself unseen, calculating $P_{\text{Katz}}(w|w_{n-1})$ will trigger a backoff to the unigram, requiring us to calculate a lower-order scaling factor $\alpha(w_{n-1})$!
* This recursive dependency makes Katz Backoff computationally expensive and difficult to scale to massive, high-vocabulary corpora.

#### 3.3.2. Stupid Backoff
Because of the heavy computational bottleneck of calculating unique $\alpha$ values for millions of contexts, Brants et al. (2007) introduced **Stupid Backoff** as a highly efficient approximation.

##### 3.3.2.1. The Simplification Mechanics
Stupid Backoff abandons the requirement of producing a mathematically proper probability distribution that sums to $1.0$. 
* It completely eliminates the calculation of $\alpha$.
* It does not discount the numerator counts for observed sequences, using the raw, unadjusted MLE relative frequency.
* If a sequence is unseen, it simply backs off to the lower-order score multiplied by a flat, context-independent step-down penalty $\lambda$:

$$
S(w_i | w_{i-N+1:i-1}) = \begin{cases} 
                            \dfrac{C(w_{i-N+1:i})}{C(w_{i-N+1:i-1})} & \text{if } C(w_{i-N+1:i}) > 0 \\
                            \\
                            \lambda S(w_i | w_{i-N+2:i-1}) & \text{otherwise} \\
                          \end{cases}
$$

This recursion terminates in the unigram score:
$$S(w_i) = \dfrac{C(w_i)}{N}$$

##### 3.3.2.2. Tuning the Step-Down Penalty $\lambda$
Unlike the mixture weights in linear interpolation (which must sum to $1.0$), the $\lambda$ in Stupid Backoff is a **flat step-down penalty** that degrades the score of lower-order predictions. It is a hyperparameter that is not learned through corpus counts; instead, it is tuned empirically on a development set. The authors found that **$\lambda = 0.4$** consistently yields optimal performance across tasks.

##### 3.3.2.3. Why "Sheer Data Volume" Compensates for Improper Normalization
While Stupid Backoff does not sum to $1.0$, it is extremely popular for web-scale datasets for two reasons:
1. **Ranking is What Matters**: In major NLP applications like Machine Translation and Automatic Speech Recognition, we use the language model to score candidate sequences and select the highest-scoring candidate via $\text{argmax}$. For this task, **absolute probabilities do not matter—only relative rankings do**. A model can rank candidates perfectly even if its scores are unnormalized.
2. **Zeros Disappear in Massive Corpora**: When training on multi-billion or trillion-token datasets (like the Google Web 1T corpus), almost all grammatically and semantically plausible bigrams and trigrams are observed. The model rarely has to trigger the backoff step, meaning that unnormalized backoff scores are seldom used, and the raw MLE counts provide highly accurate predictions.

#### 3.3.3. Linear Interpolation
Rather than choosing either the higher-order model or the lower-order model, **Interpolation** combines them by calculating a weighted average of all orders.

For a trigram model, simple **Linear Interpolation** combines unigram, bigram, and trigram MLE probabilities:

$$\hat{P}(w_n | w_{n-2}w_{n-1}) = \lambda_1 P(w_n) + \lambda_2 P(w_n|w_{n-1}) + \lambda_3 P(w_n|w_{n-2}w_{n-1})$$

To ensure this results in a valid probability distribution, the mixture weights must sum to exactly $1.0$:

$$\sum_{i} \lambda_i = 1 \quad \text{and} \quad \lambda_i \ge 0$$

These lambdas are **global constants**, meaning that the same three weights ($\lambda_1, \lambda_2, \lambda_3$) are applied uniformly across the entire corpus, regardless of what words or contexts are being evaluated.

#### 3.3.4. Context-Conditioned Interpolation
To make interpolation more powerful, we can make the mixture weights **context-conditioned**, meaning they vary dynamically depending on the preceding history.

$$\hat{P}(w_n | w_{n-2}w_{n-1}) = \lambda_1(w_{n-2:n-1}) P(w_n) + \lambda_2(w_{n-2:n-1}) P(w_n|w_{n-1}) + \lambda_3(w_{n-2:n-1}) P(w_n|w_{n-2}w_{n-1})$$

##### 3.3.4.1. Comparison: Global vs. Context-Conditioned Lambdas
The critical difference between Simple Linear Interpolation (Section 3.3.3) and Context-Conditioned Interpolation (Section 3.3.4) lies in the scope of the weights:

| Feature | Simple Linear Interpolation (3.3.3) | Context-Conditioned Interpolation (3.3.4) |
| :--- | :--- | :--- |
| **Scope** | **Global**: The same $\lambda_1, \lambda_2, \lambda_3$ values are used across the entire corpus. | **Context-Specific**: The weights $\lambda_i(w_{n-2:n-1})$ change dynamically for each unique bigram history. |
| **Sum Constraint** | $\lambda_1 + \lambda_2 + \lambda_3 = 1$ globally. | $\lambda_1(h) + \lambda_2(h) + \lambda_3(h) = 1$ locally for each history $h$. |
| **Trust Allocation** | Distributes trust uniformly, ignoring the strength of the local context. | Dynamically shifts trust based on how reliable the counts of the current context are. |

##### 3.3.4.2. Conceptual Examples
* **Scenario A (Highly Frequent Context)**: Consider predicting the word following $h = \text{"want to"}$. This bigram context occurs thousands of times in our training set. Because we have highly reliable and rich statistics for this specific context, we trust our trigram model heavily. The model dynamically assigns a very high weight to the trigram component:
  $$\lambda_3(\text{"want to"}) \approx 0.9, \quad \lambda_2(\text{"want to"}) \approx 0.08, \quad \lambda_1(\text{"want to"}) \approx 0.02$$
* **Scenario B (Extremely Rare Context)**: Consider predicting the word following $h = \text{"orange zebra"}$. This bigram context is extremely rare and might only occur once or twice in our training corpus. The trigram statistics for this history are highly volatile and unreliable. To prevent overfitting, the model dynamically shifts its trust to the lower-order models by heavily discounting the trigram weight:
  $$\lambda_3(\text{"orange zebra"}) \approx 0.05, \quad \lambda_2(\text{"orange zebra"}) \approx 0.45, \quad \lambda_1(\text{"orange zebra"}) \approx 0.50$$

We learn these context-conditioned weights from a separate **held-out corpus** (data not used for gathering N-gram counts) using optimization algorithms like the iterative **Expectation-Maximization (EM) algorithm** to find values that maximize the likelihood of the held-out validation data.


### 3.4. Advanced Variable-Length N-Grams

Classic N-gram models peaked in the mid-2000s because storing explicit tables for $n > 5$ leads to an exponential explosion in memory. However, modern innovations have revived interest in N-gram models for ultra-large corpora.

#### 3.4.1. Suffix Trees and Suffix Arrays
Instead of precomputing and storing massive, sparse N-gram tables in memory, modern implementations store the raw training text in a highly compressed index structure called a **Suffix Tree** or **Suffix Array**.
* Counts for any arbitrary context length can be retrieved on-demand at inference time in $O(\text{length})$ time.
* This eliminates the need for precomputed tables and allows scaling N-grams to trillions of tokens.

#### 3.4.2. The Infinigram ($\infty$-gram)
The **Infinigram** model (Liu et al., 2024) exploits suffix arrays to perform unbounded, variable-length language modeling without a fixed $N$ constraint.

* **Dynamic $N$ Selection**: For each step in the sequence, the model searches for the longest historical context $w_{i-n+1:i-1}$ that has a positive count in the corpus.
* **Handling Zeros**: While the denominator prefix is guaranteed to have a count $> 0$, the numerator $w_{i-n+1:i}$ can still be zero. Rather than utilizing complex count-based smoothing, the Infinigram dynamically interpolates its unbounded N-gram with a high-performing neural model:
$$P_{\text{Infinigram}}(w_i | \text{context}) = \lambda P_{\text{N-gram}}(w_i | w_{i-n+1:i-1}) + (1-\lambda) P_{\text{Neural}}(w_i | \text{context})$$

> **Infinigram Example**:\
> Consider predicting the next word in: `"The water is so transparent at the bottom..."`\
> Instead of truncating the context to a fixed window (e.g., $3$ words for a trigram), the Infinigram query server can search the suffix tree of a multi-trillion token corpus to find counts for the entire $8\text{-gram}$ context, resolving the prediction with maximum historical fidelity.

# Module 2 Study Notes: Foundations of N-gram Language Modeling

## 4. Evaluating Language Models

Developing and deploying language models requires a rigorous, consistent mechanism for evaluation. This process is rarely done to reach an absolute score; instead, we evaluate models to answer a fundamental question: **Did the design choices we made (context length, smoothing algorithm, hyperparameters) actually make our language model better?**



### 4.1. Evaluation Methodologies

#### 4.1.1. Extrinsic vs. Intrinsic Evaluation
To assess the performance of a language model, we can choose between two main methodologies:

##### 4.1.1.1. Extrinsic Evaluation (End-to-End Evaluation)
The gold standard for evaluating a language model is to embed it directly in a downstream real-world application (such as Automatic Speech Recognition or Machine Translation) and measure how much the final application's performance improves. 
* **Process**: We run the entire system twice—once with the old language model and once with the new candidate model. We then compare the system's output accuracy (e.g., Word Error Rate in speech, or BLEU score in translation).
* **Disadvantages**: This is extremely expensive and time-consuming. Running a massive downstream NLP pipeline for every minor tweak in a language model prohibits rapid iteration. Furthermore, it is difficult to optimize a single general-purpose language model if it is meant to support multiple different downstream applications.

##### 4.1.1.2. Intrinsic Evaluation
As an alternative to expensive downstream tests, we can perform an **intrinsic evaluation**. This assesses the quality of a model independent of any specific application, allowing researchers to run rapid, lightweight experiments.
* **The Operational Concept**: A superior language model is one that assigns a higher probability to real, grammatical, and natural language sequences than a poor model. If a model cannot distinguish a good sentence from "word salad," it is because it assigns too much probability mass to bad sequences and too little to good ones. Thus, **given a text collection and two alternative language models, the model that assigns a higher probability to that text is the better model**.

#### 4.1.2. Dataset Splits: Training, Development, and Test Sets
To evaluate our model without bias, we must divide our available data into three strictly non-overlapping datasets:

```
+---------------------------------------------------------------------------------+
|                                  TOTAL CORPUS                                   |
+------------------------------------+------------------------+-------------------+
|            TRAINING SET            |    DEVELOPMENT SET     |     TEST SET      |
|  - Used to collect counts & MLE    |  - Used to optimize    |  - Held-out       |
|    parameter estimates             |    lambdas / smoothing |  - Evaluated ONCE |
|  - Large majority of the corpus    |  - Drawn same as test  |  - No leakage     |
+------------------------------------+------------------------+-------------------+
```

1. **Training Set**: The corpus from which we extract our N-gram counts to compute the Maximum Likelihood Estimates. It constitutes the vast majority of our text.
2. **Development Set (Devset / Validation Set)**: A separate portion of text drawn from the same distribution as the test set. We use the devset for rapid experimentation, debugging, and tuning hyperparameters (such as setting the $\lambda$ weights in linear interpolation or the $k$ value in Add-k smoothing).
3. **Test Set (Held-Out Set)**: A strictly withheld dataset that is not touched during any phase of training or hyperparameter tuning. We run our model on the test set **only once** (or a very few times) at the very end of our development cycle to obtain an unbiased estimate of how well our model generalizes to unseen data.

#### 4.1.3. Data Contamination
If we accidentally allow any part of our test set to bleed into the training set, we commit **data contamination** (or "training on the test set").
* **Consequence**: Since the model has already seen the test sentences, it will assign them an artificially high probability. This introduces a massive, optimistic bias, making our perplexity scores look deceptively low and completely invalidating our evaluation.



### 4.2. Intrinsic Evaluation Metrics

#### 4.2.1. The Failure of Direct Probabilities (Numerical Underflow)
While the joint probability of a test corpus $W = w_1 w_2 \dots w_N$ is our fundamental yardstick, computing this joint probability directly is practically impossible:
* By the chain rule, $P(W)$ is the product of hundreds of thousands of conditional probabilities:

  $$P(W) = \prod\limits_{i=1}^N P(w_i | w_{1:i-1})$$

* Since each term $P(w_i | w_{1:i-1}) \le 1.0$ (and is usually extremely small), multiplying them together will cause the product to trend toward zero exponentially quickly.
* For any test set of a realistic size, this multiplication will immediately result in **numerical underflow**, where the value becomes smaller than a computer's floating-point system can store, rounding to exactly $0.0$.

#### 4.2.2. Log Probabilities and Cross Entropy
To eliminate the risk of numerical underflow, we perform all language model storage and computations in **log space**. 
* **The Log-Space Identity**: Multiplying probabilities in linear space is equivalent to adding their logarithms in log space:

  $$p_1 \times p_2 \times p_3 \times p_4 = \exp(\log p_1 + \log p_2 + \log p_3 + \log p_4)$$

* By converting each probability to a log (typically base 2 or natural log), we transform extremely small positive decimals into stable negative numbers (ranging from $-\infty$ to $0$).
* Pushing the log inside the product converts the product into a summation:

  $$\log_2 P(W) = \sum\limits_{i=1}^N \log_2 P(w_i|w_1 \dots w_{i-1})$$

* To create a length-independent metric, we divide this joint log probability by the number of tokens $N$ in our test sequence. This gives us our formal definition of **Cross-Entropy** (commonly represented as $H(W)$):

  $$H(W) = -\dfrac{1}{N} \log_2 P(w_1 w_2 \dots w_N) = -\dfrac{1}{N} \sum\limits_{i=1}^N \log_2 P(w_i|w_1 \dots w_{i-1})$$

* **Intuition**: Cross-entropy measures the **average, per-word log-probability** that the model assigns to the test corpus.

#### 4.2.3. Perplexity
Historically, the standard reporting metric for language models is **Perplexity (abbreviated as PP or PPL)**, which is defined as $2$ raised to the power of the cross-entropy:

$$
\begin{alignat*}{4}
&&H(W) &= -\dfrac{1}{N} \log_2 P(w_1 \dots w_N) && \text{By definition of cross-entropy rate approximation} && \\
&&\text{Perplexity}(W) &= 2^{H(W)} && \text{By definition of perplexity in information theory} && \\
&& &= 2^{-\dfrac{1}{N} \log_2 P(w_1 \dots w_N)} && \text{Substituting the expression for } H(W) && \\
&& &= \left( 2^{\log_2 P(w_1 \dots w_N)} \right)^{-\dfrac{1}{N}} && \text{Applying the exponent power rule: } a^{bc} = (a^b)^c && \\
&& &= [P(w_1 \dots w_N)]^{-\dfrac{1}{N}} && \because 2^{\log_2 x} = x \text{ (Inverse function identity)} && \\
&& &= \sqrt[N]{\dfrac{1}{P(w_1 w_2 \dots w_N)}} && \text{Rewriting negative fractional exponent as reciprocal root} && \\
&& &= \sqrt[N]{\prod_{i=1}^N \dfrac{1}{P(w_i | w_1 \dots w_{i-1})}} && \text{Decomposing via the chain rule} && \\
\end{alignat*}
$$

Because of the reciprocal (inverse) in this equation, **perplexity has an inverse relationship with probability**.
* A model that is better at predicting the test set will assign it a **higher probability**, resulting in a **lower perplexity**.
* **Minimizing perplexity is mathematically equivalent to maximizing the test set probability**.

#### 4.2.4. Perplexity as the Weighted Average Branching Factor
To build a strong physical intuition for perplexity, we can think of it as the **weighted average branching factor** of the language. The branching factor of a language is simply the number of possible next words that can follow any given word.

> **The 3-Color Artificial Language Example**:
> Imagine a simple, non-probabilistic language whose vocabulary consists of only three colors:
> $$L = \{\text{red}, \text{blue}, \text{green}\}$$
> If any color can follow any other color with equal likelihood, the branching factor is exactly $3$.
> 
> Let's analyze a test set $T = \text{"red red red red blue"}$ under two different Language Models (LMs):

##### **Model A (No Information / Uniform Model)**
This model assumes all words are equally likely:
$$P(\text{red}) = \dfrac{1}{3}, \quad P(\text{green}) = \dfrac{1}{3}, \quad P(\text{blue}) = \dfrac{1}{3}$$

Let's compute the perplexity of Model A on our test set $T$ (length $N = 5$) using our multi-step derivation format:

$$
\begin{alignat*}{4}
&&\text{perplexity}_A(T) &= [P_A(\text{"red red red red blue"})]^{-\dfrac{1}{5}} && \text{By definition of perplexity for a sequence of length } 5 \text{} && \\
&& &= \left[ P_A(\text{"red"}) \times P_A(\text{"red"}) \times P_A(\text{"red"}) \times P_A(\text{"red"}) \times P_A(\text{"blue"}) \right]^{-\dfrac{1}{5}} && \text{Assuming independence (unigram model)} && \\
&& &= \left[ \left(\dfrac{1}{3}\right)^4 \times \left(\dfrac{1}{3}\right)^1 \right]^{-\dfrac{1}{5}} && \text{Substituting the uniform probabilities} && \\
&& &= \left[ \left(\dfrac{1}{3}\right)^5 \right]^{-\dfrac{1}{5}} && \text{Simplifying exponents} && \\
&& &= \left(\dfrac{1}{3}\right)^{-1} && \text{Applying } (a^b)^c = a^{b \times c} \text{ where } 5 \times -\dfrac{1}{5} = -1 && \\
&& &= 3 && \text{Since } \left(\dfrac{1}{x}\right)^{-1} = x \text{} && \\
\end{alignat*}
$$

Because Model A has no information, its perplexity is exactly $3$—meaning that at every step, it is "perplexed" by an average of exactly $3$ equal choices.

##### **Model B (Probabilistic Model)**
Now suppose we train Model B on a corpus where `"red"` is highly predominant:
$$P(\text{red}) = 0.8, \quad P(\text{green}) = 0.1, \quad P(\text{blue}) = 0.1$$

Let's compute the perplexity of the same test set $T$ under Model B:

$$
\begin{alignat*}{4}
&&\text{perplexity}_B(T) &= [P_B(\text{"red red red red blue"})]^{-\dfrac{1}{5}} && \text{By definition of perplexity} && \\
&& &= \left[ P_B(\text{"red"}) \times P_B(\text{"red"}) \times P_B(\text{"red"}) \times P_B(\text{"red"}) \times P_B(\text{"blue"}) \right]^{-\dfrac{1}{5}} && \text{Assuming unigram independence} && \\
&& &= \left[ (0.8)^4 \times (0.1)^1 \right]^{-\dfrac{1}{5}} && \text{Substituting Model B's probabilities} && \\
&& &= \left[ 0.4096 \times 0.1 \right]^{-\dfrac{1}{5}} && \because 0.8^4 = 0.4096 && \\
&& &= [0.04096]^{-\dfrac{1}{5}} && \text{Simplifying the product} && \\
&& &= \dfrac{1}{\sqrt[5]{0.04096}} && \text{Converting to reciprocal root notation} && \\
&& &\approx 1.89 && \text{Evaluating the inverse fifth root} && \\
\end{alignat*}
$$

**Intuition**: Even though the vocabulary still contains $3$ colors, because `"red"` is extremely predictable and occurs frequently in our test set, Model B is much less "surprised". Its perplexity of $1.89$ tells us that, on average, the model's uncertainty at each step is equivalent to selecting from a pool of only $1.89$ equally likely options rather than the full $3$.



### 4.3. Empirical Trends and Practical Issues

#### 4.3.1. Performance Comparison (The WSJ Experiment)
To see how perplexity measures performance in practice, consider an experiment where unigram, bigram, and trigram models were trained on **38 million words** of the Wall Street Journal (WSJ) and tested on **1.5 million words** from the same source:

| Model Type | Perplexity (WSJ Test Set) | Relative Error Reduction |
| :--- | :--- | :--- |
| **Unigram** | **962** | *Baseline* |
| **Bigram** | **170** | **82%** reduction from Unigram |
| **Trigram** | **109** | **36%** reduction from Bigram |

This experiment demonstrates two critical facts:
1. **Longer contexts yield better (lower) perplexity**: As we increase $n$, our model has more information to make its next-word predictions, resulting in higher probabilities assigned to the test set, which translates to a lower perplexity.
2. **Why we report Perplexity over Entropy**: Moving from a bigram to a trigram results in a major **61-point drop** in perplexity, but only a **0.7-bit improvement** in entropy. Perplexity has a much wider range, making minor modeling improvements highly discernible and easy to track. (It is also far more impressive to report a "36% relative reduction in perplexity" to a supervisor than a "0.7-bit entropy improvement"!)

#### 4.3.2. Practical Challenges of Language Model Evaluation
While perplexity is an exceptionally useful tool, applying it in the real world comes with several severe hurdles:

1. **The Vocabulary Constraint**: **Perplexities of two different language models are ONLY comparable if they use identical vocabularies**. If Model A has a vocabulary of $50,000$ words and Model B has a pruned vocabulary of $10,000$ words, Model B will naturally have a lower perplexity simply because it is choosing from fewer alternatives. This is a mathematical artifact, not an indication of a better model.
2. **The Tokenizer Trap**: Changes in tokenization methods (such as word-level vs. character-level vs. Byte-Pair Encoding subword tokenizers) completely change the number of tokens $N$ in the denominator of our cross-entropy calculation. This makes comparing perplexity values across different tokenizers mathematically invalid.
3. **Corpus and Genre Diversity**: Language models are highly sensitive to the genre and dialect of their training corpus. A model trained on the Wall Street Journal will perform terribly (yielding massive, near-infinite perplexities) if evaluated on Shakespeare or social media text because the vocabulary, syntactic patterns, and slang will not align.
4. **The Intrinsic Limit**: Ultimately, **an improvement in perplexity does not guarantee an improvement in your downstream task**. The history of NLP is littered with models that showed a lower perplexity on paper but failed to provide any measurable improvement in actual Speech Recognition or Machine Translation accuracy. Therefore, intrinsic perplexity improvements should always be validated with an end-to-end extrinsic evaluation when possible.
