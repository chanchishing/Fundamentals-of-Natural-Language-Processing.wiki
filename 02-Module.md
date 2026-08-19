# Module 2 Study Notes: Foundations of N-gram Language Modeling

## 1. Introduction to Probabilistic Language Models

Probabilistic language models (or **language models** for short) are the first of the three pillars of modern Natural Language Processing (NLP) [1]. At their core, they provide a mathematically sound and powerful way to reason about language by assigning probabilities to sequences of linguistic elements [1].

---

### 1.1. Core Concepts and NLP Applications

#### 1.1.1. Definition of a Probabilistic Language Model
A **probabilistic language model** is a system that assigns a probability to a sequence of linguistic elements [1]. These elements can exist at multiple levels of granularity [1]:
* **Characters**: Individual letters or symbols.
* **Tokens**: Subword units or pieces of words.
* **Words**: Individual lexical items (the most common focus in classical models).
* **Phrases, Sentences, or Paragraphs**: Larger linguistic constructs.

Whether we are calculating the probability of a specific sentence occurring in a language, or predicting what word is most likely to follow a given sequence, we are utilizing a language model [1].

#### 1.1.2. Core NLP Applications
Language models act as the core scoring or generation engines behind nearly all modern NLP applications [3, 6].

##### 1.1.2.1. Automatic Speech Recognition (ASR)
In ASR, the system processes an audio signal to generate a space of possible discrete candidate word sequences [6]. The language model's role is to score these candidates and select the one with the highest probability as the correct transcription [7].

Formally, given an input audio signal $x$, the system uses an abstraction function $\text{GEN}(x)$ to propose a set of candidate text sequences [7]. The system then selects the optimal sequence $\hat{w}$ that maximizes the probability [7]:

$$
\hat{w} = \arg\max_{w \in \text{GEN}(x)} P(w)
$$

> **Math Intuition (Argmax)**: 
> If you are not familiar with $\arg\max$, think of it as a "selector" rather than a calculator. While the $\max$ function returns the *highest value* itself (e.g., $\max(0.1, 0.8) = 0.8$), $\arg\max$ (argument of the maximum) returns the *input label* that produced that highest value (e.g., if $P(\text{"back soonish"}) = 0.8$ and $P(\text{"bassoon dish"}) = 0.1$, then $\arg\max P(w) = \text{"back soonish"}$).

##### 1.1.2.2. Machine Translation (MT)
Machine Translation operates similarly to ASR [7]. Given a source text, a generator produces multiple candidate translations in the target language [7]. The language model scores these target-language candidates by assigning a joint probability to each, and the system selects the candidate with the highest probability [7]:

$$
\hat{w} = \arg\max_{w \in \text{GEN}(\text{source})} P(w)
$$

This ensures that the translation is fluent and grammatical in the target language [65].

##### 1.1.2.3. Classification and Sentiment Analysis (The "Summary Statement" Trick)
In text classification (such as sentiment analysis of customer reviews), we want to determine if a review is positive or negative [7]. However, computing the raw probability of a review $P(\text{review})$ directly does not tell us anything about its emotional polarity [8]. 

To solve this, we can employ a clever **summary statement trick** [8]:
1. We append a positive summary statement (e.g., `"In short our stay was comfortable"`) to the review and compute the probability of the entire combined text [8, 9].
2. We append a negative summary statement (e.g., `"In short our stay was uncomfortable"`) to the same review and compute its probability [8, 9].
3. We make the assumption that the summary statement that is semantically consistent with the context will yield a higher joint probability [8].
4. We compare the two probabilities and select the label corresponding to the higher scoring version [8]:

$$
\text{Sentiment} = \arg\max_{s \in \{\text{positive}, \text{negative}\}} P(\text{Review} \circ \text{Summary}_s)
$$

#### 1.1.3. Auto-regressive Generation
We can also use language models as **generators** by exploiting their ability to predict the next word [8]. The process is called **auto-regressive generation** because the model generates text step-by-step, feeding its own previous outputs back into the context for the next step [9, 10].

The step-by-step algorithm is as follows [9, 10]:
1. Given an initial context (e.g., a hotel review plus the beginning of a summary prompt: `"In short our stay was"`), the language model outputs a probability distribution over all possible next words in the vocabulary [9].
2. We randomly sample a word from this distribution (respecting the probabilities; i.e., more probable words have a higher chance of being selected) [9].
3. We append the chosen word to the context [10].
4. We repeat this process, utilizing the newly expanded context to predict the subsequent word [10].

Through this iterative feedback loop, the model can generate a long, coherent summary statement that is highly consistent with the original context [10].

---

### 1.2. Mathematical Foundations: The Chain Rule

To compute the probability of a sequence of words, we must connect our ability to predict the next single word with our ability to score an entire multi-word sequence [10].

#### 1.2.1. The Frequentist Dilemma
In probability theory, the **frequentist perspective** estimates the probability of an event by counting how many times it occurs out of all possible trials [4, 5]. For example, if we count sunny days in Boulder, Colorado, we might find it is sunny $300$ out of $365$ days, yielding an estimated probability of sunny weather of [5]:

$$
P(\text{sunny}) = \frac{300}{365} \approx 82\%
$$

However, trying to apply this directly to sentences fails completely [5]:
$$
P(\text{sentence}) = \frac{C(\text{sentence})}{\text{Total number of sentences in the universe}}
$$

This approach is mathematically problematic for two major reasons [5, 70]:
1. **The Numerator is often Zero**: Language is highly creative [5, 70]. New sentences are formulated constantly, and many perfectly natural sentences will have a count of zero in any available corpus simply because they have never been written down before [5, 18].
2. **The Denominator is Ill-defined**: The set of possible sentences in a language is theoretically infinite [5]. Dividing by infinity or an unknown enormous number yields useless probability estimates [5].

#### 1.2.2. The Chain Rule of Probability
The **Chain Rule of Probability** resolves this dilemma by allowing us to factor the joint probability of an entire sequence into a product of conditional probabilities [11].

For any two events $A$ and $B$, the conditional probability of $B$ given $A$ is defined as the ratio of their joint probability to the probability of the evidence $A$ [11]:

$$
P(B|A) = \frac{P(A \cap B)}{P(A)}
$$

By multiplying both sides by $P(A)$, we get [11]:

$$
P(A \cap B) = P(A) P(B|A)
$$

If we treat a sequence of words $A$ followed by $B$ as the compound event $A \cap B$, we can write [11]:

$$
P(A, B) = P(A) P(B|A)
$$

By extending this logic inductively to a sequence of $n$ words, $w_1, w_2, \dots, w_n$, we factor the joint probability as [11, 12]:

$$
\begin{alignat*}{4}
&& P(w_1, w_2) &= P(w_1) P(w_2|w_1) && \text{By definition of conditional probability for two events} && \\
&& P(w_1, w_2, w_3) &= P(w_1, w_2) P(w_3|w_1, w_2) && \text{Treating } (w_1, w_2) \text{ as a single compound event} && \\
&& &= P(w_1) P(w_2|w_1) P(w_3|w_1, w_2) && \because P(w_1, w_2) = P(w_1) P(w_2|w_1) && \\
&& P(w_1 \dots w_n) &= P(w_1) P(w_2|w_1) \dots P(w_n|w_1 \dots w_{n-1}) && \text{Extending by induction to length } n && \\
&& &= \prod_{k=1}^n P(w_k|w_1 \dots w_{k-1}) && \text{Written compactly in product notation} && \\
\end{alignat*}
$$

> **Math Intuition (Product Notation $\prod$)**:
> If you have seen $\sum$ (Sigma) for summation, $\prod$ (capital Pi) is its multiplicative sibling. Instead of adding terms together, $\prod$ means you multiply them. For example:
> $$
> \prod_{k=1}^3 x_k = x_1 \times x_2 \times x_3
> $$
> This allows us to represent the product of many conditional probabilities in a compact, elegant mathematical form [12].

#### 1.2.3. Intuitive Probability of Short Sequences
By decomposing the joint probability of a sentence into a product of conditional probabilities, the complex task of scoring a whole sentence becomes a series of intuitive, transparent word-prediction steps [14]:

Consider the phrase: `"its water is so transparent"` [12]. Using the chain rule, we write [12]:

$$
P(\text{"its water is so transparent"}) = P(\text{"its"}) \times P(\text{"water" | "its"}) \times P(\text{"is" | "its water"}) \times P(\text{"so" | "its water is"}) \times P(\text{"transparent" | "its water is so"})
$$

Each individual component in this multiplication has a clear, intuitive meaning that we can easily estimate using counts from a text collection (corpus) [13, 14]:
* **$P(\text{"its"})$**: The prior probability of seeing the word `"its"` [13]. Think of this like picking a word at random from a giant book [13]. It is simply the fraction of all words in our corpus that are `"its"` [13].
* **$P(\text{"water" | "its"})$**: The probability of seeing `"water"` given that the previous word was `"its"` [14]. To calculate this, we find all occurrences of `"its"` in our corpus, and then measure what fraction of those are immediately followed by `"water"` [14].
* **$P(\text{"is" | "its water"})$**: Out of all occurrences of the phrase `"its water"` in the corpus, what fraction are followed by `"is"`? [14]

This factoring grounds our sequence probabilities in simple, physical frequencies of word co-occurrences [14]. However, as we will discuss in the next section, when the context length $n$ grows, we run into a major practical hurdle: **sparsity** [14, 18].
