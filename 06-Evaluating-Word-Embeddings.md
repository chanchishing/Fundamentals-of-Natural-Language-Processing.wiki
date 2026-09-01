# 6: Evaluating Word Embeddings

With the emergence of numerous vector space architectures—ranging from sparse, count-based representations to dense, predictive learning models—the field of Natural Language Processing requires rigorous, standardized methods to assess embedding quality. The common mathematical language of the vector space model provides a unique opportunity to apply identical evaluation frameworks across highly diverse algorithms. This section explores the dual paradigms of intrinsic and extrinsic evaluation, analyzes similarity and association metrics, details spatial visualization techniques, and evaluates relational reasoning using vector arithmetic.

## 1.1. Evaluation Paradigms

### 1.1.1. Intrinsic vs. Extrinsic Evaluation Principles
When evaluating word representations, NLP practitioners distinguish between two fundamental evaluation methodologies:
1. **Intrinsic Evaluation:** This paradigm assesses the quality of word embeddings by measuring their internal semantic and syntactic properties directly within the vector space. These evaluations are typically computational, fast, and independent of any specific downstream application. Common intrinsic tasks include calculating the correlation between vector similarity and human gold-standard similarity scores, nearest neighbor probing, and solving word analogy problems.
2. **Extrinsic Evaluation:** This paradigm judges word embeddings by using them as input representations for a downstream, real-world NLP application (such as sentiment analysis, named entity recognition, machine translation, or text classification) and measuring the final system performance. 

**The Extrinsic Primacy:** While intrinsic metrics are highly useful for rapid hyperparameter tuning and diagnosing model properties, they are ultimately only diagnostic proxies. Word representations should fundamentally be judged using extrinsic evaluations—that is, by their efficacy in practical downstream tasks—since a model that excels on an intrinsic analogy task may not necessarily yield the highest performance in a complex application.

### 1.1.2. Absolute vs. Relative Cosine Metrics
The primary mathematical tool used to query a vector space is **cosine similarity**, which measures the cosine of the angle between two word vectors. For any two dense $d$-dimensional word embeddings $\overrightarrow{v}$ and $\overrightarrow{w}$, the cosine similarity is defined as the dot product of the vectors divided by the product of their $L_2$ Euclidean lengths:

$$\begin{alignat*}{4}
&& \text{cosine}(\overrightarrow{v}, \overrightarrow{w}) &= \dfrac{\overrightarrow{v} \cdot \overrightarrow{w}}{|\overrightarrow{v}| |\overrightarrow{w}|} && \text{Definition of cosine similarity} \\
&& &= \dfrac{\sum_{i=1}^d v_i w_i}{\sqrt{\sum_{i=1}^d v_i^2} \sqrt{\sum_{i=1}^d w_i^2}} \quad && \text{Expand dot product and L2 norms element-wise} \\
\end{alignat*}$$

While the raw cosine similarity score provides a continuous value, interpreting its absolute magnitude is highly problematic in practice:
* **Absence of Universal Cutoffs:** There is no universal absolute cosine threshold (such as $0.9$ or $0.7$) that indicates a semantic relationship. Absolute values are heavily influenced by the training corpus, vocabulary size, and the dimensionality of the vector space. For instance, a word like *wit* may have its closest neighbor *humor* at a cosine similarity of only $0.59$ in a given space, which is conceptually a strong relationship despite a low absolute score.
* **The Importance of Relative Ranking:** Rather than relying on absolute thresholds, evaluation systems prioritize **relative rankings** among the nearest neighbors. A robust model is characterized by a high density of semantically related terms at the top of the ranked list, followed by a significant numerical drop-off when transitioning to unrelated terms, rather than a smooth, high-magnitude continuum of scores.

## 1.2. Intrinsic Similarity and Association Evaluations

### 1.2.1. Nearest Neighbor Probing and Semantic Neighborhoods
**Nearest neighbor probing** is a fundamental diagnostic technique that extracts the top $N$ closest vectors to a target word vector $\overrightarrow{w}$ as measured by cosine similarity:
* **Extracting Latent Concepts:** Probing with a sentiment-bearing word like *awful* or *delightful* extracts corresponding sentiment-aligned terms without requiring any pre-defined, human-engineered sentiment lexicons. The spatial structure organically encodes these properties during training.
* **Extracting Structural and Temporal Knowledge:** Word embeddings can capture rich, structured world knowledge. Probing with the name of a state (e.g., *Colorado*) extracts names of geographically adjacent states, roughly ordered by physical distance. Probing with months of the year (e.g., *February*) extracts a complete list of calendar months, where the descending cosine order corresponds closely to the temporal distance from the probe month.
* **The Single-Vector Polysemy Bottleneck:** Probing also exposes the critical limitation of static embeddings: they represent a word as a **single, static vector** regardless of how many distinct meanings that word has. For example, in a month-probing task, the month *May* is frequently missing from the retrieved neighbors. This occurs because the vector for *May* is heavily diluted during training by its highly frequent homonym—the auxiliary verb *may*—resulting in a coordinate position that lies far away from the calendar month cluster.
* **Computational Optimization (Locality-Sensitive Hashing):** In a large vocabulary of size $|V|$, calculating the cosine similarity between a target word and all other $|V|-1$ words to find the nearest neighbors is computationally expensive ($O(|V| \cdot d)$ complexity). To mitigate this bottleneck, systems use approximate nearest neighbor (ANN) techniques, such as **locality-sensitive hashing (LSH)**. LSH pre-processes and indexes the dense vectors into discrete "buckets" based on their spatial orientation. The search is then optimized by performing cosine comparisons only against the representative centroids of the buckets, and then searching within the matching bucket.

### 1.2.2. Human Judgment Datasets
To evaluate if a model's coordinate layout matches human linguistic intuition, researchers compare system-generated similarities against gold-standard datasets compiled from human experiments. Key datasets include:
1. **Rubenstein and Goodenough (1965):** One of the earliest semantic evaluation sets. It contains $65$ noun pairs rated by subjects on a scale of $0$ (no similarity) to $4$ (perfect synonymy). While foundational, the dataset is extremely small, limited strictly to nouns, confined to American English, and contains outdated vocabulary terms that have fallen into disuse (such as *madhouse*).
2. **WordSim-353 (Finkelstein et al., 2002):** A widely used dataset containing $353$ noun pairs rated on a scale of $0$ to $10$ (e.g., the pair *plane - car* receives an average rating of $5.77$).
3. **SimLex-999 (Hill et al., 2015):** A highly rigorous, modern dataset containing $999$ pairs. It spans multiple parts of speech (including concrete and abstract nouns, verbs, and adjectives) and was specifically designed to separate true similarity from simple relatedness.
4. **The TOEFL Dataset (Landauer and Dumais, 1997):** A collection of $80$ multiple-choice synonym questions from the Test of English as a Foreign Language. The system must select the correct synonym for a target word from four choices (e.g., determining that *levied* is closest to *imposed*).

### 1.2.3. Spearman's Rank Correlation
Because human evaluators and computational vector models use completely different numeric scales, direct absolute comparison of scores is impossible. To evaluate the similarity mapping rigorously, we use the **Spearman Rank Correlation Coefficient ($\rho$)**. 

Let $N$ represent the total number of word pairs in our evaluation dataset. For each word pair $i$, we compute:
1. The rank of the pair according to human ratings.
2. The rank of the pair according to the cosine similarity scores generated by our model.

The Spearman correlation coefficient evaluates the linear relationship between these two ranked variables:

$$ \rho = 1 - \dfrac{6 \sum_{i=1}^N d_i^2}{N(N^2 - 1)} $$

Where:
* $d_i$ is the difference between the human rank and the model's cosine rank for the $i$-th word pair.
* $N$ is the total number of word pairs evaluated.
* The coefficient $\rho$ ranges strictly from $-1$ to $+1$, where $1$ represents perfect rank alignment, $-1$ represents perfect anti-correlation, and $0$ indicates no statistical correlation. State-of-the-art embedding models typically achieve Spearman correlation values above $0.8$ on standard benchmarks.

### 1.2.4. Semantic Similarity vs. Relatedness (Association)
A critical issue in vector space evaluation is the conceptual confusion between **semantic similarity** and **word relatedness (association)**:
* **Semantic Similarity:** Two words are similar if they share taxonomic or physical features. They are typically synonyms or hypernyms (e.g., *cat* and *dog*, or *vanish* and *disappear*).
* **Word Relatedness (Association):** Two words are related if they co-participate in the same semantic field, eventive frames, or everyday scenarios, even if they share zero physical features. For example, *surgeon* and *scalpel*, *dog* and *leash*, or *coffee* and *cup* are highly associated but are not taxonomically similar.

**The Cosine Conflation:** Because word co-occurrence counts and Word2Vec prediction objectives are both driven by context windows, the resulting cosine similarities in our vector spaces inherently capture **relatedness/association**, not pure similarity. Consequently, a model will position *dog* extremely close to both *puppy* (similar) and *leash* (associated). Evaluators must utilize structured datasets like SimLex-999 to carefully distinguish a model's capacity for true semantic similarity from its raw associative strength.

## 1.3. Spatial Structure Analysis and Visualization

### 1.3.1. Dimensionality Reduction via t-SNE
Because human spatial reasoning is limited to two or three dimensions, visualizing high-dimensional embedding spaces (typically $100$ to $300$ dimensions) requires mathematical projections. The most common technique is **t-Distributed Stochastic Neighbor Embedding (t-SNE)**. 

The t-SNE algorithm is a non-linear dimensionality reduction technique that maps high-dimensional vectors to a low-dimensional manifold (usually 2D) while preserving local pairwise similarities. It models the probability that a pair of high-dimensional points are neighbors, constructs a corresponding probability distribution in the 2D space, and minimizes the Kullback-Leibler divergence between the two distributions. This allows researchers to visually inspect the organic clustering of semantic neighborhoods, such as polar sentiments or topical groupings.

### 1.3.2. Hierarchical Clustering and Taxonomic Dendrograms
To analyze the global taxonomic structure encoded within a vector space, we can combine pairwise similarities with unsupervised clustering algorithms. A highly effective approach is **bottom-up (agglomerative) hierarchical clustering** to construct a **dendrogram** (a hierarchical tree structure):

#### Mathematical Step-by-Step Construction Algorithm:
1. **Initialization:** Treat each of the $M$ word vectors in the vocabulary as a standalone leaf node in a tree.
2. **Find the Closest Pair:** Calculate the pairwise cosine similarities between all active nodes in the pool. Find the two nodes with the highest similarity score, breaking ties arbitrarily. 
   * *Example:* Suppose the algorithm identifies the vectors for *wrist* ($\overrightarrow{w}\_{\text{wrist}}$) and *ankle* ($\overrightarrow{w}\_{\text{ankle}}$) as the closest pair in the space.
3. **Merge and Average:** Create a new parent node in the tree that links these two child nodes. Calculate the embedding vector for this new parent node by taking the element-wise average of the child vectors:

   $$\overrightarrow{p} = \dfrac{\overrightarrow{w}\_{\text{wrist}} + \overrightarrow{w}\_{\text{ankle}}}{2}$$

4. **Update Pool:** Remove the original child nodes (*wrist* and *ankle*) from the active pool of candidates and insert the newly created parent node representing the *wrist-ankle* cluster.
5. **Iterate:** Repeat Steps 2 through 4. In the next iteration, the algorithm might find that *shoulder* is the closest active vector to the parent node vector $\overrightarrow{p}$, merging them to form a larger *limb* cluster. 
6. **Termination:** Continue this pairwise merging process until only a single root node remains, uniting the entire vocabulary. 

The resulting hierarchical tree structure beautifully captures the underlying taxonomic relations of the domain, demonstrating how vector spaces naturally store class-subclass hierarchies (such as anatomy or zoology) without manual human programming.

## 1.4. Relational and Analogical Reasoning

### 1.4.1. The Parallelogram Model
Word embeddings do not just store static word similarities; they also capture **relational similarity**. In 1973, Rumelhart and Abrahamson demonstrated that simple vector spaces encode relational structures that cosine similarity alone cannot reveal. They proposed the **parallelogram model** to solve word analogies of the form:

$$ a \text{ is to } b \text{ as } c \text{ is to } d \quad (\text{written as } a : b :: c : d) $$

The model assumes that the relational offset vector (the direction and magnitude of the translation vector) from word $a$ to word $b$ is approximately identical to the offset from word $c$ to the target word $d$:

$$\begin{alignat*}{4}
&& \overrightarrow{b} - \overrightarrow{a} &\approx \overrightarrow{d} - \overrightarrow{c} && \text{Assume relational offset vectors are equal} \\
&& \overrightarrow{b} - \overrightarrow{a} + \overrightarrow{c} &\approx \overrightarrow{d} && \text{Add context vector } \overrightarrow{c} \text{ to both sides} \\
&& \overrightarrow{d} &\approx \overrightarrow{b} - \overrightarrow{a} + \overrightarrow{c} \quad && \text{Solve for the target vector} \\
\end{alignat*}$$

Because the resulting mathematically combined vector is highly unlikely to land exactly on any existing vocabulary word's coordinates, we find the predicted word $\hat{d}^*$ by searching for the nearest neighbor in our vocabulary using cosine similarity:

$$\hat{d}^* = \underset{x \in V}{\text{argmax}} ~ \text{cosine}(x, \overrightarrow{b} - \overrightarrow{a} + \overrightarrow{c})$$

#### Relational Examples:
1. **Lexical Gender:** $\overrightarrow{\text{king}} - \overrightarrow{\text{man}} + \overrightarrow{\text{woman}} \approx \overrightarrow{\text{queen}}$.
2. **Morphological Syntax:** $\overrightarrow{\text{stronger}} - \overrightarrow{\text{strong}} + \overrightarrow{\text{clear}} \approx \overrightarrow{\text{clearer}}$ (comparative) or $\overrightarrow{\text{strongest}} - \overrightarrow{\text{strong}} + \overrightarrow{\text{clear}} \approx \overrightarrow{\text{clearest}}$ (superlative).
3. **World Knowledge:** $\overrightarrow{\text{Paris}} - \overrightarrow{\text{France}} + \overrightarrow{\text{Italy}} \approx \overrightarrow{\text{Rome}}$.

### 1.4.2. Limitations, Caveats, and Cognitive Critiques
While the parallelogram model's ability to solve analogies is mathematically elegant and historically celebrated, researchers have identified several critical caveats and limitations:
* **The Input Word Exclusion Rule:** If the nearest neighbor search is conducted over the entire vocabulary, the argmax function will frequently return one of the input words themselves (for example, the analogy *cherry:red :: potato:x* often returns *potato* or *potatoes*). To prevent this trivial matching, the three query input words ($a$, $b$, and $c$) must be explicitly excluded from the candidate search pool.
* **Relation Specificity:** The parallelogram model is highly sensitive to the specific relations being tested. It performs exceptionally well on frequent words, small physical distances, and highly regular grammatical or encyclopedic relations (such as capitals or verb inflections). However, its performance drops drastically on abstract relations, lexical semantics (such as part-whole), or complex lexicographic associations.
* **Cognitive Simplification:** Modern cognitive scientists argue that the linear offset vector calculation of the parallelogram model is too mathematically simplistic to capture the rich, dynamic human cognitive process of analogical reasoning. Human analogy-making involves structured mapping and domain alignment, which cannot be fully represented by a static, global subtraction-and-addition operation on high-dimensional vectors.

# Section 7: Applying Word Embeddings

In previous sections, we explored how semantic meaning can be represented as coordinates in dense, low-dimensional vector spaces and how these spaces are learned and evaluated. However, a fundamental question remains: *How do we leverage these continuous representation models to solve practical, real-world natural language tasks?* This section examines the transition from hand-engineered features to learned word embeddings, detailing sequence representation strategies, the mathematical mechanics of trigram language modeling with logistic regression, and the synthesis of the three foundational pillars of modern Natural Language Processing.

## 7.1. Feature Engineering vs. Representation Learning

### 7.1.1. Manual Feature Extraction
In classical natural language processing, text classification algorithms (such as binary logistic regression) do not operate on raw text strings directly. Instead, raw text must be converted into structured numerical vectors via **manual feature engineering**. The design of these features is a task-specific, laborious process that occurs outside the learning algorithm, often relying on linguistic intuition and domain expertise.

To represent a text sequence (such as a hotel or product review), classical models construct sparse, handcrafted feature vectors containing metrics such as:
1.  **Sentiment Lexicons:** Counts of tokens that appear in pre-defined lists of positive words (e.g., *fabulous, charming*) and negative words (e.g., *creepy, faded*).
2.  **Polarity Modifiers:** Binary flags or counts indicating the presence of negation terms (such as *not, no, never*) which alter the semantic orientation of neighboring words.
3.  **Syntactic Indicators:** Counts of specific grammatical parts of speech, such as personal pronouns (*I, we, they*), which can correlate with subjective or deceptive registers.
4.  **Stylistic and Punctuation Features:** Sentence length, average word length, and the occurrence of emphasis punctuation (such as exclamation marks or capitalization).

Once these features are extracted, a document is mapped to a low-dimensional vector of hand-picked numerical values:

$$ \overrightarrow{x} = [x_1, \, x_2, \, \dots, \, x_F]^T $$

Where $F$ represents the total number of hand-engineered features (typically a very small number, such as $F = 7$). The learning algorithm then operates exclusively on $\overrightarrow{x}$ to compute weights, meaning the original textual context is permanently discarded.

### 7.1.2. The Deceptive Review Detection Challenge
The limitations of manual feature engineering become starkly apparent when confronting highly subtle linguistic classification problems, such as **deceptive review detection** (identifying fake online reviews). Fake reviews are written by individuals who pose as genuine consumers but have no actual experience with the underlying product or service. These reviews are highly sophisticated: they can carry either highly positive or highly negative sentiment depending on whether they are commissioned to promote or defame a business, meaning standard sentiment lexicons are completely useless as discriminative features.

Studies demonstrate that humans are incredibly poor at distinguishing truthful reviews from deceptive ones, typically performing **slightly worse than chance** (under $50\%$ accuracy). Because the cues of deception are deeply latent and counter-intuitive, domain experts cannot easily design explicit, hand-engineered features to capture them. For example, deceptive reviews might subtly vary in their distribution of pronouns, verbs, or structural complexity—patterns that defy simple dictionary counts.

This difficulty motivates the paradigm of **representation learning**. Instead of relying on humans to speculate about which features indicate truthfulness or deception, we supply the raw word sequence directly to the classifier using pre-trained dense embeddings, allowing the gradient-based optimization algorithm to discover the optimal latent features itself during training.

## 7.2. Sentiment and Text Classification with Dense Embeddings

### 7.2.1. Embedding Concatenation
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

### 7.2.2. Vector Pooling Strategies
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

## 7.3. Trigram Language Modeling with Single-Layer Logistic Regression

### 7.3.1. Probabilistic Next-Word Prediction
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

### 7.3.2. Trigram Logistic Regression Language Model Architecture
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

### 7.3.3. The Pre-train and Fine-tune Paradigm
The development of this architecture introduces the highly influential **pre-train and fine-tune paradigm** in natural language processing:
1.  **Self-Supervised Pre-training:** We first learn high-quality, general-purpose word embeddings (our target matrix $W$) from massive, unannotated text corpora using a self-supervised task (such as the Skip-Gram with Negative Sampling binary classification game). This step requires zero human labeling effort and embeds rich linguistic, syntactic, and world knowledge directly into the coordinate space.
2.  **Supervised Fine-tuning:** We then initialize our downstream task model (such as a sentiment classifier or next-word predictor) using these pre-trained embeddings. We train our task-specific classifier weights (such as the matrix $W_{	ext{LM}}$) using supervised, human-labeled target data. 

Depending on the task setup, we can choose either to keep the pre-trained embeddings frozen (learning only the classifier weights to save compute) or allow the gradients to flow all the way back into the embeddings, slightly shifting the word coordinates to specialize them for the specific downstream task (fine-tuning the embeddings).

## 7.4. The Three Pillars of Modern NLP: Synthesis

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