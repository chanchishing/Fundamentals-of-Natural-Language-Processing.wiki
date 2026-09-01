# 7: Applying Word Embeddings

In previous sections, we explored how semantic meaning can be represented as coordinates in dense, low-dimensional vector spaces and how these spaces are learned and evaluated. However, a fundamental question remains: *How do we leverage these continuous representation models to solve practical, real-world natural language tasks?* This section examines the transition from hand-engineered features to learned word embeddings, detailing sequence representation strategies, the mathematical mechanics of trigram language modeling with logistic regression, and the synthesis of the three foundational pillars of modern Natural Language Processing.

## 1.1. Feature Engineering vs. Representation Learning

### 1.1.1. Manual Feature Extraction
In classical natural language processing, text classification algorithms (such as binary logistic regression) do not operate on raw text strings directly. Instead, raw text must be converted into structured numerical vectors via **manual feature engineering**. The design of these features is a task-specific, laborious process that occurs outside the learning algorithm, often relying on linguistic intuition and domain expertise.

To represent a text sequence (such as a hotel or product review), classical models construct sparse, handcrafted feature vectors containing metrics such as:
1.  **Sentiment Lexicons:** Counts of tokens that appear in pre-defined lists of positive words (e.g., *fabulous, charming*) and negative words (e.g., *creepy, faded*).
2.  **Polarity Modifiers:** Binary flags or counts indicating the presence of negation terms (such as *not, no, never*) which alter the semantic orientation of neighboring words.
3.  **Syntactic Indicators:** Counts of specific grammatical parts of speech, such as personal pronouns (*I, we, they*), which can correlate with subjective or deceptive registers.
4.  **Stylistic and Punctuation Features:** Sentence length, average word length, and the occurrence of emphasis punctuation (such as exclamation marks or capitalization).

Once these features are extracted, a document is mapped to a low-dimensional vector of hand-picked numerical values:

$$ \overrightarrow{x} = [x_1, \, x_2, \, \dots, \, x_F]^T $$

Where $F$ represents the total number of hand-engineered features (typically a very small number, such as $F = 7$). The learning algorithm then operates exclusively on $\overrightarrow{x}$ to compute weights, meaning the original textual context is permanently discarded.

### 1.1.2. The Deceptive Review Detection Challenge
The limitations of manual feature engineering become starkly apparent when confronting highly subtle linguistic classification problems, such as **deceptive review detection** (identifying fake online reviews). Fake reviews are written by individuals who pose as genuine consumers but have no actual experience with the underlying product or service. These reviews are highly sophisticated: they can carry either highly positive or highly negative sentiment depending on whether they are commissioned to promote or defame a business, meaning standard sentiment lexicons are completely useless as discriminative features.

Studies demonstrate that humans are incredibly poor at distinguishing truthful reviews from deceptive ones, typically performing **slightly worse than chance** (under $50\%$ accuracy). Because the cues of deception are deeply latent and counter-intuitive, domain experts cannot easily design explicit, hand-engineered features to capture them. For example, deceptive reviews might subtly vary in their distribution of pronouns, verbs, or structural complexity—patterns that defy simple dictionary counts.

This difficulty motivates the paradigm of **representation learning**. Instead of relying on humans to speculate about which features indicate truthfulness or deception, we supply the raw word sequence directly to the classifier using pre-trained dense embeddings, allowing the gradient-based optimization algorithm to discover the optimal latent features itself during training.

## 1.2. Sentiment and Text Classification with Dense Embeddings

### 1.2.1. Embedding Concatenation
To bypass manual feature engineering, we can represent a document by directly utilizing the pre-trained dense embeddings of its constituent words. Under the **embedding concatenation** strategy, a text sequence consisting of $T$ words is represented by looking up the $d$-dimensional embedding for each word and concatenating them sequentially into a single, high-dimensional vector:

$$ \overrightarrow{x} = [\overrightarrow{e}_1, \,\, \overrightarrow{e}_2, \,\, \dots, \,\, \overrightarrow{e}_T] $$

Where:
*   $\overrightarrow{e}_t$ represents the $1 	\times d$ dense embedding row vector for the word at position $t$ in the sequence.
*   $\overrightarrow{x}$ is the resulting concatenated sequence vector of size $1 	\times Td$.

#### The Dimension and Parameter Scale Challenge
While concatenation preserves the exact sequential order of the input words, it introduces a severe parametric scaling bottleneck. 

Let us analyze a concrete scenario to illustrate this using standard dimensions:
*   Input Sequence Length ($T$): $64$ words
*   Dense Embedding Dimension ($d$): $512$
*   Number of Target Classes ($C$): $3$ (e.g., negative, neutral, positive sentiment)

The concatenated input vector $\overrightarrow{x}$ has a dimension of:

$$ 	\text{Dimension}(\overrightarrow{x}) = 1 	\times (T \cdot d) = 1 	\times (64 \cdot 512) = 1 	\times 32,768 $$

To map this $32,768$-dimensional input vector to logits over $3$ classes, our classification weight matrix $W$ must have dimensions of $(T \cdot d) 	\times C$, which scales the total number of weights to:

$$ 	\text{Total Weights} = 32,768 	\times 3 = 98,304 $$

In contrast to a classical feature-engineered model which might learn only $21$ weights (from $F = 7$ features mapped to $3$ classes), learning over $98,000$ parameters places a massive burden on the optimization process. To prevent severe overfitting and achieve mathematical convergence, such models require significantly more training data and longer optimization runs.

#### The Variable Length Problem: Truncation and Padding
Furthermore, classical classifiers (like logistic regression) require a static, fixed-size input vector. However, natural language documents are inherently variable in length ($T$ is not constant). To apply concatenation, we must establish a fixed sequence length limit, denoted as $L_{	\text{max}}$, and perform two standard preprocessing steps:
1.  **Truncation:** If an input document is longer than our limit ($T > L_{	\text{max}}$), we discard all words beyond the threshold, representing only the first $L_{	\text{max}}$ tokens.
2.  **Padding:** If an input document is shorter than our limit ($T < L_{	\text{max}}$), we pad the remaining slots using a special, dummy zero-vector $\overrightarrow{0}$ of size $1 	\times d$ to fill the space up to $L_{	\text{max}}$.

While truncation and padding work reasonably well for short sequences (like social media posts), this approach scales terribly to long documents (such as essays or books), where setting a massive $L_{	\text{max}}$ results in extremely high-dimensional, highly sparse inputs dominated by padding vectors.

### 1.2.2. Vector Pooling Strategies
To resolve the variable length and parameter scaling bottlenecks of concatenation, we can construct a single **composite text embedding** by pooling the individual word vectors together. This operation collapses the variable sequence dimension $T$ down to a fixed size of $1 	\times d$, matching the original embedding dimension regardless of how long the document is.

For a document containing $T$ word vectors $\overrightarrow{e}_1, \overrightarrow{e}_2, \dots, \overrightarrow{e}_T$ (each of size $1 	\times d$), the three most common pooling operators are:

1.  **Sum Pooling:**
    We compute the element-wise sum of all word vectors in the sequence:

    $$\overrightarrow{h}\_{	\text{sum}} = \sum\limits_{t=1}^T \overrightarrow{e}\_t$$

2.  **Mean Pooling:**
    We compute the element-wise mathematical average of the word vectors:

    $$\overrightarrow{h}\_{	\text{mean}} = \dfrac{1}{T} \sum\limits_{t=1}^T \overrightarrow{e}\_t$$

3.  **Element-wise Max Pooling:**
    We extract the maximum coordinate value along each of the $d$ dimensions independently across all words in the sequence:

    $$\overrightarrow{h}\_{	\text{max}} = \left[ \max(e_{1,1}, \dots, e_{T,1}), \,\, \max(e_{1,2}, \dots, e_{T,2}), \,\, \dots, \,\, \max(e_{1,d}, \dots, e_{T,d}) \right]$$

    Where $e_{t,i}$ represents the coordinate value of the $t$-th word in the $i$-th dimension.

#### Why Pooling Strategies Work: Neighbor Hood Amplification
At first glance, pooling might seem to discard valuable structural information: it acts as a **bag-of-words** operator over embeddings, completely ignoring the syntactic ordering of the words. However, pooling is incredibly effective in practice due to the geometric clustering properties of embedding neighborhoods:

Recall that semantically related terms occupy nearby regions in the vector space. In a sentiment analysis task, a positive review will naturally contain a high density of positive terms (such as *amazing, terrific, fabulous*) that lie in the same spatial neighborhood. Conversely, negative reviews will be populated with words cluster in the negative neighborhood (such as *bad, worst, disappointing*).

When we apply sum, mean, or max pooling to a positive review, the coordinates of the overlapping positive dimensions reinforce and **exaggerate each other**, creating a combined document vector $\overrightarrow{h}$ that is pushed deep into the positive semantic neighborhood. The classification algorithm easily discovers and associates these amplified regions with the correct target labels during training, all while keeping the parameter space extremely small:

$$ 	\text{Total Weights} = d 	\times C = 512 	\times 3 = 1,536 	\text{ weights} $$

This represents a massive, near 100-fold parameter reduction from the concatenation approach.

## 1.3. Trigram Language Modeling with Single-Layer Logistic Regression

### 1.3.1. Probabilistic Next-Word Prediction
Recall from previous modules that the task of **Language Modeling** is to assign a probability to a sequence of words. We factor the joint probability of a sequence of $N$ words as the product of each word's conditional probability given its complete historical context:

$$ P(w_1, w_2, \dots, w_N) = \prod_{i=1}^N P(w_i | w_1, w_2, \dots, w_{i-1}) $$

#### The N-gram Sparsity Bottleneck
In classical $N$-gram language models, we make a **Markov assumption** stating that the probability of a word depends only on the preceding $N-1$ words rather than the entire history. For a **trigram language model** ($N = 3$), we estimate the conditional probability of the next word given only the preceding two words using Maximum Likelihood Estimates (MLE) from corpus counts:

$$ P_{	\text{MLE}}(w_t | w_{t-2}, w_{t-1}) = \dfrac{	\text{count}(w_{t-2}, w_{t-1}, w_t)}{	\text{count}(w_{t-2}, w_{t-1})} $$

Even in massive training corpora, this count-based approach suffers from a catastrophic **sparsity bottleneck**. Because the number of possible word combinations scales exponentially with sequence length, a vast majority of valid trigrams will never be observed during training, yielding a raw MLE count of $0$. If we encounter a sentence during testing such as *"I left the house and forgot to feed my pooch,"* and the trigram *"feed my pooch"* was unseen, the model assigns a sequence probability of exactly $0$. 

Historically, this forced the development of highly complex smoothing and backoff algorithms to redistribute probability mass. 

#### The Embedding Solution
The root cause of the sparsity problem is that count-based models treat words as discrete, independent dimensions: they have no concept of word similarity. If the model has never seen *"feed my pooch,"* but has seen *"feed my dog"* millions of times, it cannot leverage this similarity because the coordinate representations for *pooch* and *dog* are completely orthogonal.

Word embeddings completely solve this bottleneck. Because our pre-trained spaces map *pooch* and *dog* to nearby coordinates, a model trained on word vectors can automatically generalize its predictions: it reasons that because *pooch* is close to *dog*, the probability of following *"feed my"* with *pooch* should be highly similar to following it with *dog*.

### 1.3.2. Trigram Logistic Regression Language Model Architecture
To operationalize this, we construct a trigram language model using a single-layer, multi-class logistic regression architecture that maps preceding word embeddings to a probability distribution over our entire vocabulary $V$.

```
Context Words:           [  w_{t-2}  ]           [  w_{t-1}  ]
                              │                       │
Embeddings (1 x d):      [ ec{e}_{t-2} ]       [ ec{e}_{t-1} ]
                              └───────────┬───────────┘
                                          ▼  (Concatenate)
Input Vector (1 x 2d):   [      ec{x} = [ec{e}_{t-2}, ec{e}_{t-1}]      ]
                                          │
                                          ▼  (Multiply by Weight Matrix W_LM: 2d x |V|)
Logits Vector (1 x |V|): [                      ec{z}                       ]
                                          │
                                          ▼  (Apply Softmax)
Probability (1 x |V|):   [                      ec{p}                       ]
```

#### Step 1: Input Vector Construction
Let the preceding context consist of two words, $w_{t-2}$ and $w_{t-1}$. We retrieve their respective $1 	\times d$ pre-trained word embeddings, $\overrightarrow{e}\_{t-2}$ and $\overrightarrow{e}\_{t-1}$, and concatenate them into a single row vector $\overrightarrow{x}$ of size $1 	\times 2d$:

$$ \overrightarrow{x} = [\overrightarrow{e}_{t-2}, \,\, \overrightarrow{e}_{t-1}] $$

#### Step 2: Logit Projection
To calculate a score (logit) for every possible word in our vocabulary $V$ acting as the next word, we right-multiply the input vector $\overrightarrow{x}$ by a trained language modeling weight matrix $W\_{	\text{LM}}$ of size $2d 	\times |V|$:

$$ \overrightarrow{z} = \overrightarrow{x} W_{	\text{LM}} $$

Where:
*   $W_{	\text{LM}}$ is the parameter matrix of size $2d 	\times |V|$ to be learned.
*   $\overrightarrow{z}$ is a logit row vector of size $1 	\times |V|$, where coordinate $z_i$ represents the raw, unnormalized score for vocabulary word $i$.

#### Step 3: Probability Estimation (The Softmax Layer)
To convert these raw logits into a valid probability distribution where all elements are positive and sum to $1.0$, we pass the logit vector $\overrightarrow{z}$ through the **softmax function**:

$$ P(w_t = i \mid w_{t-2}, w_{t-1}) = p_i = \dfrac{e^{z_i}}{\sum\limits_{j=1}^{|V|} e^{z_j}} $$

This mathematical scaling guarantees that the model produces a valid probability distribution over the entire vocabulary $V$.

#### Training via Cross-Entropy Minimization
To train the parameters in $W_{	\text{LM}}$, we sweep a sliding context window over a large text corpus. For each step, we construct our input $\overrightarrow{x}$ from the first two words and define our target next word $w_t$. We represent the true target word using a **one-hot encoded vector** $\overrightarrow{y}$ of size $1 	\times |V|$, where the coordinate of the actual word is set to $1$ and all other coordinates are set to $0$.

We optimize the weights in $W_{	\text{LM}}$ by minimizing the **cross-entropy loss function** $L_{	\text{CE}}$ using Stochastic Gradient Descent:

$$ L_{	\text{CE}} = -\sum_{i=1}^{|V|} y_i \log ~ p_i = -\log ~ p_{	\text{target}} $$

During backpropagation, the gradients flow back through the softmax and matrix multiplication, adjusting the weights in $W_{	\text{LM}}$ to maximize the predicted probability of the true next word.

### 1.3.3. The Pre-train and Fine-tune Paradigm
The development of this architecture introduces the highly influential **pre-train and fine-tune paradigm** in natural language processing:
1.  **Self-Supervised Pre-training:** We first learn high-quality, general-purpose word embeddings (our target matrix $W$) from massive, unannotated text corpora using a self-supervised task (such as the Skip-Gram with Negative Sampling binary classification game). This step requires zero human labeling effort and embeds rich linguistic, syntactic, and world knowledge directly into the coordinate space.
2.  **Supervised Fine-tuning:** We then initialize our downstream task model (such as a sentiment classifier or next-word predictor) using these pre-trained embeddings. We train our task-specific classifier weights (such as the matrix $W_{	ext{LM}}$) using supervised, human-labeled target data. 

Depending on the task setup, we can choose either to keep the pre-trained embeddings frozen (learning only the classifier weights to save compute) or allow the gradients to flow all the way back into the embeddings, slightly shifting the word coordinates to specialize them for the specific downstream task (fine-tuning the embeddings).

## 1.4. The Three Pillars of Modern NLP: Synthesis

As we conclude this fundamental study of natural language processing, we can synthesize our work into the **three foundational pillars** that support all modern, state-of-the-art NLP systems:

```
                     ┌──────────────────────────────────────┐
                     │          MODERN NLP SYSTEMS          │
                     └──────────────────┬───────────────────┘
                                        │
             ┌──────────────────────────┼──────────────────────────┐
             ▼                          ▼                          ▼
 ┌──────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
 │     PILLAR ONE       │   │      PILLAR TWO      │   │     PILLAR THREE     │
 │  Language Modeling   │   │  Gradient Learning   │   │   Vector Semantics   │
 ├──────────────────────┤   ├──────────────────────┤   ├──────────────────────┤
 │ Probabilistic goals  │   │  Iterative optimization  │  Continuous coordinate │
 │ and autoregressive   │   │  of parameters via   │   │ representation of    │
 │ sequence likelihood  │   │  SGD & Cross-Entropy │   │ semantic meaning     │
 └──────────────────────┘   └──────────────────────┘   └──────────────────────┘
```

1.  **Pillar One: Language Modeling (The Probabilistic Goal)**
    Language modeling frames the processing and generation of text as a rigorous probabilistic task. By modeling the conditional sequence likelihood and next-word probability distribution, it establishes the core autoregressive framework used to generate coherent, human-like language.
2.  **Pillar Two: Gradient-Based Learning (The Optimization Machinery)**
    Gradient-based learning provides the mathematical engine required to optimize parameters automatically. Using loss functions (like cross-entropy), backpropagation, and stochastic gradient descent, it allows computers to iteratively refine millions of continuous weights to perform complex tasks from data.
3.  **Pillar Three: Vector Semantics (The Representation Scheme)**
    Vector semantics provides the representational language that makes text computable. Grounded in the Distributional Hypothesis, it maps discrete, isolated words into a continuous, dense coordinate space where geometric proximity reflects semantic meaning. Word embeddings serve as the vital repository of linguistic and world knowledge.

### 🚀 Bridging to Deep Learning
While your lecturer notes that a single-layer logistic regression model is ultimately limited in its capacity to model longcontext sequences and complex grammars, this exact three-pillar synthesis is what scales to the most powerful architectures in the field:
*   To transition to deep learning, we do not discard these pillars.
*   We preserve the exact same input representations (continuous word embeddings).
*   We preserve the exact same probabilistic goal (autoregressive language modeling).
*   We preserve the exact same optimization engine (gradient-based backpropagation).

We simply **complicate what happens in between** by stacking multiple layers of non-linear transformations (such as Feed-Forward Networks, Recurrent Neural Networks, and Transformers), unlocking the full power of modern Deep Learning for Natural Language Processing.