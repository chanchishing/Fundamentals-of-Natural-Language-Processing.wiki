## 1. Introduction to Text Classification

### 1.1. Classification as a Cognitive and Computational Process
Classification is a fundamental cognitive ability that lies at the very core of human intelligence, perception, action, and communication. In our everyday lives, we witness events, react to scenes, and perceive objects, effortlessly assigning them to classes or categories without conscious awareness. This classification process allows us to draw immediate conclusions and make decisions. However, classifications are not infallible; we can be wrong about the category we assign, the consequences of that assignment, or even the categories themselves.

In both human and machine classification, analyzing and understanding the consequences of classification errors is vital. For instance, if you are hiking in the mountains near Boulder, Colorado, and encounter a friendly domestic dog like Bella, you might correctly classify her as safe and conclude you are in no danger. But if you run into a wild wolf, you would categorize it as a threat and take immediate action. Similarly, classifying whether a wild mushroom is edible or poisonous is a life-or-death classification problem, and deciding which highway exit to take while driving is another safety-critical decision. In the computational world, Google Photos uses image classification to distinguish an Alaskan malamute from a wolf, and self-driving cars continuously classify visual scenes to detect valid highway exits in emergency situations.

In the domain of **Natural Language Processing (NLP)**, text classification assigns a label or category to a specific unit of language, known as an **observation**. This linguistic unit can range from an entire document (such as a news article) down to a single brief utterance (such as "okay" or "nope"). Assigning a text to a category provides a practical "handle" on how to handle or process that text downstream.

### 1.2. Classic Text Classification Tasks
Text classification is a ubiquitous tool with several classic applications in NLP:

#### 1.2.1. Sentiment Analysis
Sentiment analysis is the task of discerning a speaker's or writer's attitude, stance, or emotional orientation toward a specific entity, candidate, or topic. 

* **Applications:** It is widely used to analyze millions of user-generated consumer reviews of movies, hotels, and restaurants to inform corporate business models. It is also employed to monitor political discourse surrounding world events, policies, and political candidates on social media.

* **Granularity:** Sentiment classification can be:
    * *Binary:* A simple good/bad or positive/negative judgment.
    * *Scale-based:* Assigning a numerical score (such as a rating on a scale of 1 to 10).
    * *Fine-grained:* Identifying attitudes toward specific components within a text (for example, liking a movie's acting but hating its plot).

* **Domain Sensitivity:** Words that convey sentiment (words that convey an emotional stance or "affect") are often compiled into **sentiment lexicons**. Words like "fabulous" and "lousy" have stable polarities across almost all domains. However, some words are highly domain-specific; the word "long" is negative in a car review discussing "long braking distance" but highly positive when describing "long battery life" in a consumer electronics review.

* **Hotel Review Examples:** In automated systems like TripAdvisor or Hotels.com, reviews exhibit different levels of sentiment complexity:
    * *Positive:* A review expressing an overall positive opinion and a rating of 10 out of 10, even if it contains minor negative mentions like an "old building" or "time warp".
    * *Mixed:* A review containing both positive remarks (e.g., about the lobby or restaurant aesthetics) and negative remarks (e.g., about unfriendly customer service or an undesirable room location).
    * *Negative:* A review with essentially nothing positive to say about the experience.

#### 1.2.2. Email Spam Detection
An incoming email is analyzed by a spam filter, which must decide whether to categorize the message as "spam" or "not spam".

* **Spam Clues:** Spam filters rely on several textual and structural clues:
    * *Semantic Meaning:* Offers that are "too good to be true" (such as inheriting $10 billion or winning unsolicited congratulations).
    * *Formatting and Orthography:* Suspicious formatting, excessive use of colors, words written in ALL CAPS, and multiple exclamation points.
    * *Meta-textual Declarations:* Explicit labels indicating "this is an advertisement".

* **Non-binary Nature:** In realistic settings, spam filters are rarely strictly binary. They typically use a three-tier classification:
    1. *Spam:* Outright blocked or hidden so the user never sees it.
    2. *Suspect Spam:* Redirected to a dedicated spam folder or flagged with warning headers.
    3. *Not Spam:* Delivered directly to the main inbox.

* **Asymmetric Costs of Error:** The two types of classification errors carry vastly different real-world costs:
    * *False Positive (Type I Error):* Classifying a legitimate, important email (e.g., a job invitation) as spam. This is an extremely costly error.
    * *False Negative (Type II Error):* Allowing a spam email to slip into the user's main inbox. This is merely an irritation and has a low cost.

#### 1.2.3. Author Identification and Stylometry
Author identification is the task of determining the correct author of a text, which is crucial for both literary humanities and forensic linguistics.
* **Historical Milestone:** This task played a key role in the historical development of text classification. In 1964, Frederick Mosteller (spelled "Meller" in some video transcripts) and David Wallace applied Bayesian statistical methods to resolve the disputed authorship of several essays in the **Federalist Papers**. These essays were published anonymously in the late 18th century by Alexander Hamilton, James Madison, and John Jay to lobby for the adoption of the US Constitution.
* **Stylometric Clues:** Unlike sentiment analysis or spam detection, which rely heavily on topical content words, **stylometry** focuses on an author's idiosyncratic, subconscious use of low-level linguistic devices:
    * *Function Words:* Extremely common grammatical words (e.g., pronouns, prepositions, conjunctions). For example, in the Federalist Papers, Alexander Hamilton never used the word "whilst", whereas James Madison never used the word "while". Similarly, both authors used the word "by" frequently, but Madison used it twice as often as Hamilton.
    * *Punctuation:* Subconscious patterns of punctuation use.

### 1.3. Supervised Machine Learning Workflow
While text classification can be performed using handwritten rules (e.g., "If 'love' appears and is not preceded by 'don't', label as positive"), such rule-based systems are fragile, hard to maintain, and fail to handle complex feature interactions. Alternatively, prompting Large Language Models (LLMs) can be powerful but risks hallucination and lacks interpretability. Thus, the standard paradigm is **supervised machine learning**.

#### 1.3.1. Training Sets, Labeled Observations, and Gold Standard Supervision
In supervised machine learning, we assume we have a fixed, predefined set of target classes $C$ (or $Y$). We are also given a **training set** consisting of $m$ input/output observation pairs:

$$\text{training set} = \left\\{ (x^{\(1\)}, y^{\(1\)}), (x^{\(2\)}, y^{\(2\)}), \dots, (x^{\(m\)}, y^{\(m\)}) \right\\}$$

Where:
* $x^{(i)}$ represents the $i$-th input observation (the text document or utterance).
* $y^{(i)}$ represents the correct **gold standard** class label associated with that observation. The gold standard acts as the supervision signal, typically established through rigorous human annotation.
* The goal of the learning algorithm is to discover a classifier function that maps from an unseen input $x$ to its correct label $y \in Y$.

#### 1.3.2. Probabilistic Classifiers and the Argmax Decision Rule
Rather than outputting a discrete, "hard" classification directly, probabilistic classifiers (such as **logistic regression**) compute a probability distribution over the possible classes. They calculate the conditional probability of a class $c$ given the input text $T$:

$$P(c \mid T)$$

This probabilistic approach offers two major advantages:
1. **Confidence Estimation:** It provides a measure of uncertainty or confidence (e.g., we are 90% certain an email is spam vs. only 51% certain).
2. **Downstream Integration:** It allows downstream applications to delay hard decisions, making it easier to combine multiple systems.

To make a final hard classification, the system employs the **argmax strategy**. This decision rule simply selects the class $c$ that is assigned the highest conditional probability:

$$\hat{y} = \underset{c \in C}{\text{argmax }} P(c \mid T)$$

## 2. Logistic Regression: The Classification Function

### 2.1. Feature Representation and Vectorization

#### 2.1.1. Representing Text as Numeric Feature Vectors
For logistic regression to process text, we cannot feed raw words or sentences directly into the mathematical model. Instead, we must represent the text using a numerical representation. The standard approach is to represent each text observation as a **numeric feature vector**, which we denote as $\overrightarrow{x}$. A **feature** is a simple, readily discerned attribute of a text that can be captured by a numerical value and is plausibly useful as a clue for determining the class.

These features are typically extracted using computational techniques such as **regular expressions**. We can represent these features in two main ways:
1. **Count-Based Features:** Features that represent frequency, such as the number of times a certain word (e.g., a pronoun) or character (e.g., an exclamation point) appears in the text.
2. **Binary Features (Flags):** Categorical features indicating presence or absence, represented as $1$ if the feature is present and $0$ if it is not. For example, "does this review contain an ALL CAPS word?".

Once a set of $n$ features is extracted, the text is represented as an $n$-dimensional numeric vector $\overrightarrow{x}$:
$$\overrightarrow{x} = [x_1, x_2, \dots, x_n]^T$$

From this point forward, the original text itself is discarded, and the model operates strictly on this feature vector $\overrightarrow{x}$.

#### 2.1.2. Hand-designed Sentiment Lexicons and Domain-Specific Features
In classical NLP, feature engineering relies on human linguistic intuition.
* **Sentiment Lexicons:** Compiled lists of words with pre-established emotional polarity (stable affect). Words like "gorgeous," "fabulous," "tasty," and "nice" are reliably positive across domains, while "gross," "cheap," "lousy," and "abysmal" are reliably negative.
* **Domain Sensitivity:** However, many features are highly sensitive to context and domain. For instance, the adjective "long" has negative associations in a car review ("long braking distance") but positive ones in a consumer electronics review ("long battery life"). Similarly, a content word like "bathtub" has different implications in a hotel review than in a standard apartment listing.
* **Feature Interactions:** Hand-designed features can also capture interactions. For example, in period disambiguation (deciding if a period denotes the end of a sentence or an abbreviation), a period on "St." is less likely to be an end-of-sentence marker if the preceding word was capitalized (e.g., "Main St."). These are called **feature templates**.

#### 2.1.3. Hand-designed Features vs. Representation Learning
While designing features by hand using linguistic insight was the dominant paradigm, it has significant drawbacks:
1. **High Human Effort:** Hand-crafting features and feature templates requires extensive manual labor, linguistic expertise, and iterative error analysis.
2. **Sparsity and Fragility:** Hand-designed systems can be fragile when applied to new domains or shifting language patterns.

Consequently, modern NLP has shifted away from hand-designed features toward **representation learning**. In representation learning, features are learned automatically from raw text in an unsupervised or self-supervised manner, allowing the system to discover optimal representations without human intervention.

### 2.2. Linear Scoring Function

#### 2.2.1. Weighted Sum and Bias: The Raw Score
For a binary classifier, the model associates a real-valued weight $w_i$ with each feature $x_i$. The weight $w_i$ represents the importance of feature $x_i$ in predicting the positive class.
* **Positive weights** provide evidence that the text belongs to the positive class (e.g., the word "fabulous" in sentiment analysis).
* **Negative weights** provide evidence against the positive class (or in favor of the negative class, e.g., the word "lousy").
* **The Bias Term ($b$):** The bias (or intercept) is a real-valued scalar added to the weighted sum. Geometrically, the weights determine the slope of the decision boundary, while the bias determines where the boundary lies relative to the origin.

The raw model score $z$ is computed as the algebraic sum of the weighted features plus the bias term:
$$z = \left(\sum\limits_{i=1}^n w_i x_i\right) + b$$

This score $z$ represents the model's net evidence or "assessment" of how well the text fits the positive class. Since weights, features, and bias can be any real numbers, the raw score $z$ can lie anywhere from negative infinity to positive infinity on the real number line:
$$z \in (-\infty, \infty)$$

#### 2.2.2. Vectorized Notation for Scores: Dot Products and Matrix Operations
To eliminate mathematical clutter and leverage modern parallel processing hardware, we vectorize this scoring function. 
Let us define the weight vector $\overrightarrow{w}$ and the feature vector $\overrightarrow{x}$ as column vectors of size $n \times 1$:

$$
\overrightarrow{w} = \begin{bmatrix} 
                        w_1 \\ 
                        w_2 \\
                        \vdots \\
                        w_n 
                      \end{bmatrix}, \quad \overrightarrow{x} = \begin{bmatrix}
                                                                  x_1 \\
                                                                  x_2 \\
                                                                  \vdots \\
                                                                  x_n
                                                                 \end{bmatrix}
$$

Using the **dot product** notation, we can write the score $z$ as:

$$z = \overrightarrow{w} \cdot \overrightarrow{x} + b$$

Using matrix multiplication, we transpose the column vector $\overrightarrow{w}$ into a row vector $\overrightarrow{w}^T$ of size $1 \times n$. The score is then computed as the matrix product of the transposed weight vector and the feature vector plus the bias:

$$z = \overrightarrow{w}^T \overrightarrow{x} + b$$

We can make this notation even more compact by incorporating the bias term $b$ directly into our vectors. We define a dummy feature $x_0 = 1$ and set the corresponding weight $w_0 = b$. This yields our final compact scoring notation:


$$
\overrightarrow{w} = \begin{bmatrix} 
                        w_0 \\
                        w_1 \\ 
                        w_2 \\
                        \vdots \\
                        w_n 
                      \end{bmatrix}, \quad \overrightarrow{x} = \begin{bmatrix}
                                                                  x_0 \\
                                                                  x_1 \\
                                                                  x_2 \\
                                                                  \vdots \\
                                                                  x_n
                                                                 \end{bmatrix}
$$


$$z = \overrightarrow{w}^T \overrightarrow{x}$$

### 2.3. The Sigmoid Function (Binary Classification)

#### 2.3.1. Mathematical Formulation and Sigmoid Properties
The raw score $z \in (-\infty, \infty)$ is not a valid probability. To map this score into a valid probability range of $(0, 1)$, logistic regression passes $z$ through the **logistic sigmoid function**, denoted by $\sigma(z)$:
$$\sigma(z) = \dfrac{1}{1 + e^{-z}}$$

The sigmoid function has several elegant mathematical properties that make it ideal for probabilistic classification:
1. **Asymptotic Limits:**
   * As $z \to \infty$, the term $e^{-z} \to 0$, so the fraction $\sigma(z) \to 1$.
   * As $z \to -\infty$, the term $e^{-z} \to \infty$, making the denominator infinitely large, so $\sigma(z) \to 0$.
2. **Symmetry around Zero:** A raw score of $z = 0$ yields a probability of exactly $0.5$:

   $$\sigma(0) = \dfrac{1}{1 + e^{0}} = \dfrac{1}{2} = 0.5$$

   In binary classification, a probability of $0.5$ represents maximal uncertainty (50/50 split between positive and negative classes).
3. **Complementary Symmetry:** The sigmoid function satisfies the property:

   $$1 - \sigma(z) = \sigma(-z)$$

   This means we only need to compute the probability of the positive class $\hat{y} = P(y = 1 \mid \overrightarrow{x}) = \sigma(z)$. The probability of the negative class is implicitly $P(y = 0 \mid \overrightarrow{x}) = 1 - \sigma(z) = \sigma(-z)$.
4. **Differentiability:** The function is smooth and differentiable everywhere, with a simple derivative that is crucial for gradient-based learning:

   $$\dfrac{d\sigma(z)}{dz} = \sigma(z)(1 - \sigma(z))$$

#### 2.3.2. Mapping Raw Scores to Probabilities
Under this probabilistic scheme, our model's predictions are formulated as:

$$\hat{y} = P(y = 1 \mid \overrightarrow{x}) = \sigma(\overrightarrow{w}^T \overrightarrow{x} + b)$$

$$P(y = 0 \mid \overrightarrow{x}) = 1 - \sigma(\overrightarrow{w}^T \overrightarrow{x} + b)$$

To convert these "soft" probabilities into a final "hard" binary decision, the model compares the probability $\hat{y}$ to a **decision boundary**. The standard decision boundary is set at $0.5$:

$$\text{decision}(\overrightarrow{x}) = \begin{cases} 
                                           1 & \text{if } P(y = 1 \mid \overrightarrow{x}) > 0.5 \\
                                           \\
                                           0 & \text{otherwise} 
                                        \end{cases}
$$

Geometrically, since $\sigma(z) > 0.5$ when $z > 0$, this decision boundary corresponds to checking whether the raw score $z$ is positive:

$$\text{decision}(\overrightarrow{x}) = \begin{cases} 
                                          1 & \text{if } \overrightarrow{w}^T \overrightarrow{x} + b > 0 \\
                                          \\ 
                                          0 & \text{otherwise} 
                                        \end{cases}
$$

#### 2.3.3. Scoring Graph: Visualizing as a Computation Graph
We can visualize this mathematical pipeline as a **computation graph**, a structural framework that is fundamental to understanding neural networks. In this graph:
* **Nodes** represent variables (inputs, intermediate states, and outputs).
* **Directed Edges** represent computational pathways, labeled with their corresponding weights.

```
Inputs          Weights & Summation       Activation Function       Output
 (x_1) ----------( * w_1 )---------\
                                    \
 (x_2) ----------( * w_2 )----------+---> [ z = ∑ w_i x_i + b ] ---> [ σ(z) ] ---> ŷ
                                    /
 (b) ------------( * 1   )---------/
```

1. **Input Layer:** Features $x_1, x_2, \dots, x_n$ and bias $b$ are entered as input nodes.
2. **Linear Combination:** The input values are multiplied by their respective edge weights $w_i$ and summed to compute the raw score (logit) $z$.
3. **Activation Node:** The logit $z$ is passed through the sigmoid activation function node to yield the final scalar probability estimate $\hat{y}$.

### 2.4. The Softmax Function (Multiclass Classification)

#### 2.4.1. Concept of Multinomial (Multi-class) Classification
In many real-world applications, we must classify text into one of $K$ mutually exclusive categories (where $K > 2$), which is known as **multiclass** or **multinomial classification**:
* **Spam Filters:** Classifying emails into three classes: \{Spam, Suspect/Maybe, Not Spam\}.
* **Sentiment Analysis:** 3-way sentiment: \{Positive, Negative, Neutral\}.
* **Part-of-Speech Tagging:** Assigning a word to one of 30+ parts of speech.
* **Language Models:** Predicting the next word out of a vocabulary of $|V|$ possible words ($|V|$-way classification).

This "one-of- $K$" classification is distinct from **multi-label classification**, where a single text can simultaneously belong to multiple classes (e.g., a news article about Disney belonging to Sports, Business, and Entertainment simultaneously). Under one-of- $K$ classification, the true label is represented as a **one-hot vector** $\overrightarrow{y}$ of length $K$, where the correct class $c$ has $y_c = 1$ and all other entries are $0$:

$$\overrightarrow{y} = [0, \dots, 0, 1, 0, \dots, 0]^T$$

#### 2.4.2. Softmax Formula and Normalization
To handle $K$ classes, the easiest way to think about the model is as a series of $K$ separate binary classifiers. Each class $k$ has its own set of parameters (weight vector $\overrightarrow{w}_k$ and bias $b_k$), which produces a separate raw score $z_k$:

$$z_k = \overrightarrow{w}_k^T \overrightarrow{x} + b_k$$

To transform these $K$ independent raw scores into a valid probability distribution where each probability lies in the range $[0, 1]$ and their sum across all classes is exactly $1$, we use the **softmax function**:

$$\hat{y}_k = P(y_k = 1 \mid \overrightarrow{x}) = \text{softmax}(z_k) = \dfrac{e^{z_k}}{\sum\limits_{j=1}^K e^{z_j}}$$

The denominator $\sum\limits_{j=1}^K e^{z_j}$ sums the exponentiated scores of all classes, acting as a normalizer to ensure that the final scores represent a mathematically valid probability distribution.

#### 2.4.3. Softmax in Matrix Form
We can vectorize this multi-class scoring and activation process using matrices. 
We organize the weights of all $K$ classes into a single **weight matrix** $W$ of shape $K \times n$, where each row $k$ contains the weight vector $\overrightarrow{w}_k$ for class $k$:

$$
W = \begin{bmatrix} \text{---} & \overrightarrow{w}_1^T & \text{---} \\ \text{---} & \overrightarrow{w}_2^T & \text{---} \\ & \vdots & \\ \text{---} & \overrightarrow{w}_K^T & \text{---} \end{bmatrix}
$$

$$
W = \begin{bmatrix} 
      \text{---} & \overrightarrow{w}_1^T & \text{---} \\
      \text{---} & \overrightarrow{w}_2^T & \text{---} \\
                 & \vdots & \\
      \text{---} & \overrightarrow{w}_K^T & \text{---} 
    \end{bmatrix}
$$

We also organize the class-wise biases into a **bias vector** $\overrightarrow{b}$ of size $K \times 1$:

$$\overrightarrow{b} = [b_1, b_2, \dots, b_K]^T$$

Multiplying the weight matrix $W$ by our feature vector $\overrightarrow{x}$ ($n \times 1$) and adding the bias vector $\overrightarrow{b}$ yields a $K \times 1$ vector of raw scores $\overrightarrow{z}$:

$$\overrightarrow{z} = W \overrightarrow{x} + \overrightarrow{b}$$

We then apply the softmax function element-wise to the vector $\overrightarrow{z}$ to obtain our final vector of output probabilities $\hat{\overrightarrow{y}}$:

$$\hat{\overrightarrow{y}} = \text{softmax}(W \overrightarrow{x} + \overrightarrow{b})$$

#### 2.4.4. Weight Matrix as Class Prototypes
An elegant and highly intuitive way to interpret the weight matrix $W$ is to view each row vector $\overrightarrow{w}_k$ as a **class prototype** or a template for class $k$.
Because the dot product between two vectors measures their directional alignment and magnitude, the product $\overrightarrow{w}_k \cdot \overrightarrow{x}$ functions as a **similarity function**. Therefore, multiclass logistic regression is essentially:
1. Learning a high-dimensional prototype vector $\overrightarrow{w}_k$ for each of the $K$ classes during training.
2. Comparing an incoming feature vector $\overrightarrow{x}$ against all $K$ prototype vectors via dot products.
3. Assigning the highest probability to the class whose prototype is most similar to the input vector $\overrightarrow{x}$.

### Professor's Pedagogical Sidebar: Normalization vs. Exponentiation (Why Softmax?)
You might wonder: **If we just want the numbers to add up to $1$, why can't we simply take the raw scores, add them up, and divide each score by the sum?** E.g., if we have raw scores $[2, 3, 5]$, they sum to $10$, so why not assign probabilities $[0.2, 0.3, 0.5]$?

There are two critical reasons why we must use exponentiation (as in $e^{z_i}$):
1. **Handling Negative Scores:** Our raw scores $z_i$ can lie anywhere on the real number line, meaning some scores can be negative (e.g., $[-2, 1, 3]$). If we simply added them up, the sum would be $2$. If we divided by the sum, we would get a negative probability for the first class ($-1.0$), which is mathematically invalid! Exponentiation guarantees that for any real number $z_i$, the value $e^{z_i}$ is strictly positive ($e^{z_i} > 0$), preventing negative probabilities.
2. **Magnifying Contrast (The "Soft-Max" effect):** The exponential function grows very rapidly. It "squashes" smaller values and heavily amplifies the largest value. For example, if we have raw logits $z = [0.6, 1.1, -1.5, 1.2, 3.2, -1.1]$, and we compute their softmax:
   * $e^{0.6} \approx 1.82$
   * $e^{1.1} \approx 3.00$
   * $e^{-1.5} \approx 0.22$
   * $e^{1.2} \approx 3.32$
   * $e^{3.2} \approx 24.53$
   * $e^{-1.1} \approx 0.33$

   The sum is $\approx 33.22$. The resulting probabilities are:
   $$\text{softmax}(z) \approx [0.05, 0.09, 0.01, 0.10, 0.74, 0.01]$$

   Notice how the value $3.2$ is only about three times larger than $1.1$ in raw terms, but its softmax probability ($0.74$) is **more than eight times larger** than that of $1.1$ ($0.09$)! This exponential stretching creates a "soft" version of a maximum operator—giving a clear, decisive winner while keeping the entire distribution differentiable.

## 3. Mathematical Foundations: Introducing the Logit

### 3.1. Probability, Odds, and Log Odds
To understand the conceptual framework behind logistic regression, we must understand the mathematical bridge connecting raw weighted scores (which can be any real number) to valid probabilities (which must lie strictly between $0$ and $1$). 

#### 3.1.1. The Odds Ratio Definition
The first step is to reframe our standard probability $P$ (the probability of an event happening) as an **odds ratio**. In binary classification, the odds of an event is defined as the probability of the event occurring divided by the probability of the event not occurring:

$$\text{Odds}(P) = \dfrac{P}{1 - P}$$

Where:
*   $P$ is the probability of the positive class (e.g., an email being spam), where $P \in (0, 1)$.
*   $1 - P$ is the probability of the negative class (e.g., the email being legitimate).

For example, if the model assigns a probability of $0.75$ to an email being spam, the odds of it being spam are:

$$\text{Odds}(0.75) = \dfrac{0.75}{1 - 0.75} = \dfrac{0.75}{0.25} = 3$$

This is classically written in statistics and betting as **3 to 1** ($3:1$). This means that out of four possible scenarios, we expect the event to occur three times and fail to occur once. Moving from probability to odds does not add or lose any information; it is simply expressing the same underlying belief in a different mathematical form. 

*   **Domain Expansion:** As probability $P$ increases toward $1.0$, the odds ratio climbs toward infinity ($\infty$). For example, a probability of $0.95$ yields odds of $19:1$. 
*   As probability $P$ decreases toward $0.0$, the odds ratio approaches $0.0$. 
*   Therefore, the odds ratio maps the original probability space of $P \in (0, 1)$ to the positive real number line, $[0, \infty)$.

#### 3.1.2. Symmetry of Log Odds (Logits) and Mapping to the Entire Real Number Line
While mapping probabilities to $[0, \infty)$ via the odds ratio is helpful, we cannot directly model odds using a linear function because of a glaring **mathematical asymmetry**. 

Consider two opposite scenarios:
1.  An event is highly likely, with $P = 0.95$. The odds ratio is $\dfrac{0.95}{0.05} = 19$.
2.  An event is highly unlikely, with $P = 0.05$. The odds ratio is $\dfrac{0.05}{0.95} = \dfrac{1}{19} \approx 0.0526$.

These two probabilities represent symmetric, opposite degrees of belief (one is $95\%$ certain of occurring, the other is $95\%$ certain of *not* occurring). Yet, their odds ratios ($19$ and $0.0526$) are vastly different in magnitude. This severe numerical imbalance makes it extremely difficult to directly learn linear feature weights that can predict raw odds.

To solve this asymmetry, we apply the **natural logarithm** ($\ln$) to the odds ratio. This mathematical transformation is called the **logit** or the **log odds**:

$$\text{logit}(P) = \ln\left(\dfrac{P}{1 - P}\right)$$

If we compute the log odds for our symmetric probabilities:
*   $\text{logit}(0.95) = \ln(19) \approx 2.944$
*   $\text{logit}(0.05) = \ln\left(\dfrac{1}{19}\right) = -\ln(19) \approx -2.944$

Applying the logarithm reveals perfect mathematical symmetry: the log odds of complementary probabilities are equal in magnitude and opposite in sign. 

By plotting probabilities against their log odds, we achieve our ultimate mathematical goal:
*   When $P = 0.5$ (a 50/50 uncertainty), the log odds is exactly $\ln(1) = 0$.
*   As $P \to 1.0$, the log odds approaches positive infinity ($+\infty$).
*   As $P \to 0.0$, the log odds approaches negative infinity ($-\infty$).

This means the log odds function acts as a coordinate warp, perfectly mapping a bounded probability range $P \in (0, 1)$ onto the entire real number line $(-\infty, \infty)$. 

Since our linear scoring function $z = \overrightarrow{w}^T \overrightarrow{x} + b$ also outputs raw scores across the entire real number line $(-\infty, \infty)$, we can directly equate the raw score $z$ to the log odds. This provides our formal conceptual framework: **the raw weighted scores produced by our feature-based model are actually logits**.

---

### Professor's Pedagogical Sidebar: AP-Math Intuition of Logarithms and Symmetry
If you are wondering why the logarithm suddenly fixed our symmetry problem, let us look at how multiplication and division work. 

In the raw "odds" world, the relationship between opposite probabilities is multiplicative (reciprocal): $19$ and $\dfrac{1}{19}$ are reciprocals. A linear scoring model ($z = \overrightarrow{w}^T \overrightarrow{x} + b$) only knows how to perform addition and subtraction—it cannot natively handle reciprocal division.

The logarithm is a mathematical "translator" that converts multiplication into addition, and division into subtraction:
$$\ln\left(\dfrac{A}{B}\right) = \ln(A) - \ln(B)$$

By taking the log of the odds, we convert the division in our odds ratio into subtraction:
$$\ln\left(\dfrac{P}{1-P}\right) = \ln(P) - \ln(1-P)$$

When we plug in $P = 0.95$ versus $P = 0.05$, the log of the odds ratio simply swaps the terms inside the subtraction:
*   $\text{logit}(0.95) = \ln(0.95) - \ln(0.05)$
*   $\text{logit}(0.05) = \ln(0.05) - \ln(0.95) = -[\ln(0.95) - \ln(0.05)]$

This is why the log odds is perfectly symmetric around $0$. It transforms multiplicative fractions into equal-distance additive steps, allowing our simple linear model to use standard weights to add and subtract evidence.

---

### 3.2. Mathematical Derivation: From Logits back to Probabilities
Now that we have established that our raw score $z$ is the log odds (the logit) of the positive class, we need to show how to invert this relationship to recover the original probability $P$. 

#### 3.2.1. Algebraic Proof of Sigmoid from Log Odds
We begin by setting the raw linear score $z$ equal to the log odds definition:

$$z = \ln\left(\dfrac{P}{1 - P}\right)$$

Using the strict rules of algebra, we can isolate $P$ to prove that the logistic sigmoid function is the mathematically necessary result of this relationship:

$$
\begin{alignat*}{4}
&& z &= \ln\left(\dfrac{P}{1-P}\right) && \\
&& e^z &= \dfrac{P}{1-P} && \text{Exponentiate both sides to undo the natural logarithm} \\
&& e^z(1 - P) &= P && \text{Multiply both sides by } (1 - P) \text{ to clear the fraction} \\
&& e^z - P e^z &= P && \text{Distribute } e^z \text{ on the left side} \\
&& e^z &= P + P e^z && \text{Add } P e^z \text{ to both sides to group the } P \text{ terms} \\
&& e^z &= P(1 + e^z) && \text{Factor out } P \text{ on the right side} \\
&& P &= \dfrac{e^z}{1 + e^z} && \text{Divide both sides by } (1 + e^z) \text{ to isolate } P \\
&& P &= \dfrac{e^z \cdot e^{-z}}{(1 + e^z) \cdot e^{-z}} \quad && \text{Multiply the numerator and denominator by } e^{-z} \\
&& P &= \dfrac{1}{e^{-z}(1 + e^z)} && \because e^z \cdot e^{-z} = e^0 = 1 \\
&& P &= \dfrac{1}{e^{-z} \cdot 1 + e^{-z} \cdot e^z} && \text{Distribute } e^{-z} \text{ in the denominator} \\
&& P &= \dfrac{1}{e^{-z} + 1} && \because e^{-z} \cdot e^z = e^0 = 1 \\
&& P &= \dfrac{1}{1 + e^{-z}} && \text{Rearrange the denominator to reveal the standard Sigmoid function } \sigma(z) \text{} \\
\end{alignat*}
$$

Thus, we have mathematically proven that the logistic sigmoid function $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ is not an arbitrary squashing curve. It is the unique, mathematically required function that maps a linear score $z$ back to a probability, when $z$ is interpreted as a log odds ratio.

#### 3.2.2. Multiclass Extension: From Log Odds to Softmax

In a binary classification setting, the log-odds (logit) comparing the positive class ($y=1$) to the negative class ($y=0$) is defined using the simple complement of the positive class probability in the denominator:

$$\ln\left(\dfrac{P(y=1 \mid \overrightarrow{x})}{1 - P(y=1 \mid \overrightarrow{x})}\right) = \ln\left(\dfrac{P(y=1 \mid \overrightarrow{x})}{P(y=0 \mid \overrightarrow{x})}\right) = \overrightarrow{w}^T \overrightarrow{x} + b$$

However, when generalizing to a multiclass setting with $K$ classes ($K \ge 3$), using the binary "one-versus-rest" approach—where the denominator of the odds is $1 - P(y=k \mid \overrightarrow{x})$—introduces significant cognitive and computational limitations. 

#### Why We Choose a Baseline Reference Class $K$ Instead of $1 - P(y=k)$

In multiclass classification, the probability of the complement of class $k$ is a summation over all other classes:

$$1 - P(y=k \mid \overrightarrow{x}) = \sum_{j \neq k} P(y=j \mid \overrightarrow{x})$$

If we attempt to model the odds of class $k$ against its complement using a single linear function, we write:

$$\ln\left(\dfrac{P(y=k \mid \overrightarrow{x})}{1 - P(y=k \mid \overrightarrow{x})}\right) = \ln\left(\dfrac{P(y=k \mid \overrightarrow{x})}{\sum_{j \neq k} P(y=j \mid \overrightarrow{x})}\right) = \overrightarrow{w}_k^T \overrightarrow{x} + b_k$$

This formulation forces the model to learn a single weight vector $\overrightarrow{w}_k$ that distinguishes class $k$ from a highly heterogeneous mixture of all other $K-1$ classes. 

For example, in a 3-way email classification task with classes $Y = \{\text{Urgent}, \text{Normal}, \text{Spam}\}$, calculating the odds of an email being **Urgent** versus its complement yields:

$$\text{Odds}(\text{Urgent}) = \dfrac{P(\text{Urgent} \mid \overrightarrow{x})}{P(\text{Normal} \mid \overrightarrow{x}) + P(\text{Spam} \mid \overrightarrow{x})}$$

Because **Normal** and **Spam** emails are characterized by completely different linguistic features, combining them into a single "non-Urgent" category in the denominator makes it exceptionally difficult for a linear scoring function to discover stable, interpretable weights. 

To preserve clean, linear comparisons, multinomial logistic regression selects one designated class to act as a constant baseline or **reference class** (typically designated as the last class, $K$). Instead of comparing each class against "everything else," we model the **relative odds** of each class $k$ directly against our baseline anchor class $K$:

$$\text{Relative Odds}_k = \dfrac{P(y=k \mid \overrightarrow{x})}{P(y=K \mid \overrightarrow{x})}$$

By comparing every class directly to a single, static reference class $K$, the denominator remains a single class probability, ensuring that we only perform pairwise, clean comparisons (e.g., "Urgent vs. Spam" and "Normal vs. Spam").

#### Derivation of the Softmax Function from Relative Log Odds

Let the relative log-odds (logits) for each class $k \in \{1, 2, \dots, K-1\}$ with respect to the reference class $K$ be modeled as a linear score $z_k = \overrightarrow{w}_k^T \overrightarrow{x} + b_k$:

$$\ln\left(\dfrac{P(y=k \mid \overrightarrow{x})}{P(y=K \mid \overrightarrow{x})}\right) = z_k$$

By definition, for the reference class $K$ itself, its relative log-odds with respect to itself is $\ln(1) = 0$, meaning its score is static at $z_K = 0$ (and thus $e^{z_K} = e^0 = 1$). 

We can now derive the probability of any individual class $k$ using three algebraic steps:

**Step 1: Exponentiate the relative log-odds to isolate individual class probabilities in terms of the baseline probability $P(y=K \mid \overrightarrow{x})$**

$$\begin{alignat*}{4}
&& \ln\left(\dfrac{P(y=k \mid \overrightarrow{x})}{P(y=K \mid \overrightarrow{x})}\right) &= z_k && \text{Recall relative log-odds definition} \\
&& \dfrac{P(y=k \mid \overrightarrow{x})}{P(y=K \mid \overrightarrow{x})} &= e^{z_k} && \text{Exponentiate both sides of the equation} \\
&& P(y=k \mid \overrightarrow{x}) &= P(y=K \mid \overrightarrow{x}) \cdot e^{z_k} \quad && \text{Multiply both sides by } P(y=K \mid \overrightarrow{x}) \\
\end{alignat*}$$

**Step 2: Apply the probability normalization axiom (the sum of all class probabilities must equal 1) to solve for the baseline probability**

$$\begin{alignat*}{4}
&& \sum_{j=1}^K P(y=j \mid \overrightarrow{x}) &= 1 && \text{Probability axiom: all outcomes sum to } 1 \\
&& \sum_{j=1}^K \left( P(y=K \mid \overrightarrow{x}) \cdot e^{z_j} \right) &= 1 && \text{Substitute step 1 expression for each class } j \\
&& P(y=K \mid \overrightarrow{x}) \sum_{j=1}^K e^{z_j} &= 1 && \text{Factor out constant term } P(y=K \mid \overrightarrow{x}) \\
&& P(y=K \mid \overrightarrow{x}) &= \dfrac{1}{\sum_{j=1}^K e^{z_j}} \quad && \text{Divide to isolate the reference class probability} \\
\end{alignat*}$$

**Step 3: Substitute the baseline probability back into our isolated expression for class $k$ to yield the Softmax formula**

$$\begin{alignat*}{4}
&& P(y=k \mid \overrightarrow{x}) &= P(y=K \mid \overrightarrow{x}) \cdot e^{z_k} && \text{Recall the expression from step 1} \\
&& &= \left( \dfrac{1}{\sum_{j=1}^K e^{z_j}} \right) \cdot e^{z_k} \quad && \text{Substitute step 2 result for } P(y=K \mid \overrightarrow{x}) \\
&& &= \dfrac{e^{z_k}}{\sum_{j=1}^K e^{z_j}} && \text{Simplify to obtain the exact Softmax function!} \\
\end{alignat*}$$

This proof demonstrates that choosing a single reference class $K$ to act as our baseline denominator allows us to preserve independent linear models for each class log-odds, which naturally and mathematically scales into the globally normalized **Softmax function**.
