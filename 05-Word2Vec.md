# Section 5: Word2Vec

Word2Vec represents a monumental shift in natural language processing, transitioning the field from static, count-based sparse representations (like TF-IDF and PPMI) and global matrix decompositions (like Latent Semantic Analysis) to prediction-based, gradient-driven representation learning. Developed by Mikolov et al. in 2013, Word2Vec is a framework that frames representation learning as a self-supervised classification problem. Rather than performing heavy, global matrix computations, Word2Vec processes a raw text corpus incrementally, updating word coordinates to maximize predictive accuracy.

## 5.1. Classification as a Paradigm for Embedding Learning

### 5.1.1. Self-Supervised Learning from Raw Text
The primary bottleneck in traditional machine learning is the requirement for massive, human-annotated training datasets. Word2Vec overcomes this bottleneck by utilizing **self-supervised learning**. 
*   **The Self-Supervised Concept:** Self-supervised learning is a paradigm where training labels are extracted automatically from the structure of the input data itself, completely eliminating the need for manual human annotation.
*   **The Pseudo-Task (Pretext Task):** Instead of trying to directly "learn meaning," the model is trained on a binary classification pretext task: predicting whether a given context word $c$ is likely to occur near a target word $w$. 
*   **Representation as a Byproduct:** We do not actually care about the classifier's ability to solve this binary prediction task. The magic of Word2Vec is that, to solve this predictive task successfully, the model is forced to learn dense, continuous coordinates (embeddings) that capture deep semantic and syntactic relationships. Once training is complete, the classifier itself is discarded, and the learned weights are extracted to serve as our word vectors.

### 5.1.2. The Skip-Gram with Negative Sampling (SGNS) Task
Word2Vec offers two primary architectures: Continuous Bag-of-Words (CBOW) and Skip-Gram with Negative Sampling (SGNS). This section focuses on the mathematically elegant and widely-used **Skip-Gram with Negative Sampling (SGNS)** model.

The core task of SGNS is formulated as follows:
1.  **Context Window:** We slide a window of size $C$ across a corpus of raw text. At each position, the word in the center of the window is designated as the **target word ($w$)**, and the surrounding words within the window are designated as **positive context words ($c$)**.
2.  **Binary Decision:** For any pair of words $(w, c)$, the classifier must estimate the probability that context word $c$ was observed in the neighborhood of target word $w$. We represent this binary outcome as a random variable $y \in \{0, 1\}$, where:
    *   $y = 1$ ($+$) indicates that context word $c$ was indeed observed near target word $w$ (a positive sample).
    *   $y = 0$ ($-$) indicates that context word $c$ was not observed near target word $w$, but was instead drawn at random from the lexicon (a negative, noise sample).

## 5.2. Probabilistic Classifier Formulation

### 5.2.1. Target and Context Embedding Matrices
To build a classifier that operates on words, we must map discrete tokens to continuous vector spaces. Word2Vec achieves this by maintaining **two distinct embedding matrices** during training:
1.  **Target Word Matrix $W$ ($|V| 	\times d$):** This matrix contains a $d$-dimensional target vector $\overrightarrow{w}_i$ for every word $i$ in the vocabulary when that word acts as the center target word.
2.  **Context Word Matrix $C$ ($|V| 	\times d$):** This matrix contains a distinct $d$-dimensional context vector $\overrightarrow{c}_j$ for every word $j$ in the vocabulary when that word acts as a surrounding context word.

Here, $d$ represents the vector dimensionality (typically a hyperparameter in the range of $100$ to $300$) and $|V|$ is the size of the vocabulary. 

**Why Two Matrices?** Maintaining two separate matrices for the same vocabulary prevents a word vector from undergoing self-reinforcing, circular updates during gradient descent, which significantly simplifies the optimization math and stabilizes training. Once training is complete, we discard the context matrix $C$ and use the target matrix $W$ as our final word embeddings.

### 5.2.2. Logistic/Sigmoid Formulation of Pairwise Similarity
To estimate the probability that a context word $c$ occurs near a target word $w$, we need a mathematical function that takes their respective vectors, $\overrightarrow{c}$ and $\overrightarrow{w}$, and maps them to a valid probability in the range $[0, 1]$.

#### Step 1: Geometric Overlap (Dot Product)
First, we measure the geometric similarity of the two vectors using their **dot product**:

$$\text{similarity}(\overrightarrow{c}, \overrightarrow{w}) = \overrightarrow{c} \cdot \overrightarrow{w}$$

Because our vectors are not normalized to unit length during training, this dot product can range from $-\infty$ to $+\infty$.

#### Step 2: Probabilistic Scaling (The Logistic Sigmoid Function)
To squash this unbounded similarity score into a valid probability, we pass the dot product through the **logistic sigmoid function** 

$$ \sigma(x) = \dfrac{1}{1 + e^{-x}} \text{~;~~where $x=\overrightarrow{c} \cdot \overrightarrow{w}$} $$

*   As $x 	\to +\infty$, $e^{-x} 	\to 0 \implies \sigma(x) 	\to 1$. If two vectors point in nearly the same direction and have large magnitudes, their co-occurrence probability approaches $1.0$.
*   As $x 	\to 0$, $e^{-0} = 1 \implies \sigma(0) = \dfrac{1}{2}$. If two vectors are orthogonal ($90^\circ$ apart), the dot product is $0$, meaning there is a $50/50$ chance of co-occurrence (equivalent to a random guess).
*   As $x 	\to -\infty$, $e^{-x} 	\to +\infty \implies \sigma(x) 	\to 0$. If two vectors point in opposite directions, their co-occurrence probability approaches $0.0$.

#### Step 3: Positive Probability Formulation
The probability that context word $c$ is a real, positive neighbor of target word $w$ is defined as:

$$ P(+|w,c) = \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) = \dfrac{1}{1 + e^{-\overrightarrow{c} \cdot \overrightarrow{w}}} $$

#### Step 4: Negative Probability Formulation
Conversely, the probability that word $c$ is a negative sample (a randomly drawn noise word that did not naturally occur with $w$) is the complement:

$$ P(-|w,c) = 1 - P(+|w,c) = 1 - \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) $$

Using the algebraic identity $1 - \sigma(x) = \sigma(-x)$, we can express the negative probability elegantly as:

$$ P(-|w,c) = \sigma(-\overrightarrow{c} \cdot \overrightarrow{w}) = \dfrac{1}{1 + e^{\overrightarrow{c} \cdot \overrightarrow{w}}} $$

### 5.2.3. Multi-Word Context Probability
The Skip-Gram architecture operates under the **independence assumption**, which states that given a target word $w$, the occurrences of all surrounding context words within the window are conditionally independent of one another.

Under this assumption, the joint probability of observing a complete context window of positive words $c_{1:2C}$ around target word $w$ is simply the product of their individual probabilities:

$$ P(c_{1:2C}|w) = \prod_{i=1}^{2C} P(+|w, c_i) = \prod_{i=1}^{2C} \sigma(\overrightarrow{c}_i \cdot \overrightarrow{w}) $$

## 5.3. The Training Mechanics of SGNS

### 5.3.1. Positive and Negative Sample Generation
During training, we sweep through our raw text corpus to generate positive and negative training instances.
1.  **Positive Samples:** For every sliding window position, we extract the center target word $w$ and its actual neighbor context words $c$. Each observed pair generates a positive training sample $(w, c)$ labeled with $y = 1$.
2.  **Negative Samples:** If we only trained our model on positive samples, the optimization would trivialise: the model could simply make all vector coordinates infinitely large and identical, yielding a similarity of $+\infty$ and a probability of $1.0$ for every pair. To prevent this, we must feed the model **negative samples** labeled with $y = 0$. For every true positive pair $(w, c)$, we generate $k$ negative pairs $(w, n_j)$ by pairing target word $w$ with a random noise word $n_j$ drawn from the vocabulary.

#### The Weighted Unigram Noise Distribution
To generate negative samples, we do not draw words completely uniformly from our vocabulary. If we did, we would constantly draw extremely rare words that provide very little training signal. Conversely, if we drew words based strictly on their raw unigram frequency, we would constantly draw ubiquitous grammatical particles (like *the*, *and*, *of*) that do not help the model learn semantic distinctions.

To strike the perfect balance, Word2Vec draws noise words from a **weighted unigram distribution** raised to the power of $\alpha = 0.75$:

$$ P^{\alpha}(w) = \dfrac{	\text{count}(w)^{\alpha}}{\sum\limits_{w'} 	\text{count}(w')^{\alpha}} \quad (\text{with } \alpha = 0.75) $$

**Math Intuition: Exponentiation, Re-Normalization, and Zipf's Law**

To understand why raising counts to the power of $\alpha = 0.75$ achieves this ideal balance, we must explore how this exponent interacts with **Zipf's Law**. Zipf's Law states that the frequency of any word in a natural language corpus is inversely proportional to its rank in the frequency table. This creates a highly skewed distribution: a tiny handful of "stopwords" (like *the*, *and*, *of*) dominate the corpus, while the vast majority of the vocabulary consists of a massive, extremely long tail of rare words.

The $\alpha = 0.75$ transformation alters this distribution through a two-step mathematical process:

1. **Step 1: Direct Exponentiation (Absolute Scaling)**
   We are raising unigram probabilities $P(w)$ (which are fractions between $0$ and $1$) to a power less than $1.0$. Mathematically, for any fraction $x \in (0, 1)$, raising it to a power $\alpha < 1.0$ strictly increases its absolute value:

   $$x^{\alpha} > x \quad \text{for } \alpha < 1.0$$
   
   This absolute scaling boosts *every* word, but its relative impact is heavily biased toward rare terms:
   * **For a high-frequency word (e.g., *the*):** If $P(\text{the}) = 0.09$, raising it to $0.75$ yields $0.09^{0.75} \approx 0.1643$ (a modest **$1.8\times$** absolute increase).
   * **For a rare word (e.g., *platypus*):** If $P(\text{platypus}) = 0.000016$, raising it to $0.75$ yields $0.000016^{0.75} \approx 0.000253$ (a massive **$15.8\times$** absolute increase).

2. **Step 2: Re-Normalization and the Corpus-Dependent Denominator**
   To convert these raised terms back into a valid probability distribution, we must divide each raised term by the sum of all raised terms across our entire vocabulary:

   $$S = \sum\limits_{i=1}^{|V|} P(w_i)^{0.75}$$
   
   Because every single term in this summation has strictly increased ($P(w_i)^{0.75} > P(w_i)$), the sum $S$ is guaranteed to be strictly greater than the original sum of probabilities, which was $1.0$:

   $$S > 1.0$$
   
   **This sum  dependent on the specific characteristics of your training data:
   * **Vocabulary Size ($|V|$):** Every unique word in your vocabulary adds a new raised fraction to the summation. A corpus with $100,000$ unique words will yield a much larger sum $S$ than a corpus with only $5,000$ words.
   * **The Zipfian Long Tail:** Because natural language has a massive long tail, the cumulative effect of summing thousands of boosted rare words is immense. For example, if we have $10,000$ rare words that collectively represent $10\\%$ of our corpus ($P(w_k) = 0.00001$ each), their raw sum is $0.10$. Once raised to $0.75$, their unnormalized sum becomes $10,000 \times 0.00001^{0.75} \approx 1.778$—a massive surge that heavily inflates the denominator $S$.
   
   If we assume a typical medium-sized English vocabulary where $S \approx 5.4$, dividing by this newly inflated, corpus-dependent denominator shifts the final relative probabilities dramatically:
   * **The high-frequency word shrinks:**

     $$P^{0.75}(\text{the}) = \dfrac{0.1643}{S} \approx \dfrac{0.1643}{5.4} \approx 0.0304 \quad (\text{a } 3\times \text{ reduction from its original } 0.09)$$
   * **The rare word expands:**

     $$P^{0.75}(\text{platypus}) = \dfrac{0.000253}{S} \approx \dfrac{0.000253}{5.4} \approx 0.000047 \quad (\text{a } 3\times \text{ expansion from its original } 0.000016)$$

By coupling exponentiation with re-normalization over a Zipfian distribution, Word2Vec dynamically compresses the probability gap between common and rare terms. This ensures that rare words are drawn often enough to receive meaningful gradient updates, while preventing common stopwords from dominating negative sampling.


### 5.3.2. The SGNS Loss Function Formulation
For a single target word $w$, its natural context neighbor $c$, and $k$ randomly drawn negative noise words $n_1, n_2, \dots, n_k$, we want our neural network classifier to simultaneously:
1.  **Maximize** the probability that the real context word co-occurs with $w \implies 	ext{Maximize } P(+|w, c)$.
2.  **Maximize** the probability that the noise words do not co-occur with $w \implies 	ext{Maximize } \prod_{j=1}^k P(-|w, n_j)$.

Using the joint probability of these independent events, we write our local objective function as a product:
$$ 	ext{Objective} = P(+|w, c) 	imes \prod_{j=1}^k P(-|w, n_j) = \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \prod_{j=1}^k \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) $$

In deep learning, we prefer optimizing sums rather than products to prevent numerical underflow. We therefore apply the natural logarithm ($\log$) to transform the product into a sum:
$$ \log(	ext{Objective}) = \log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) + \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) $$

Finally, because gradient-based optimizers are designed to minimize loss rather than maximize objective functions, we multiply by $-1$ to define our **SGNS Loss Function ($L_{	ext{SGNS}}$)** for a single training step:

$$ L_{	ext{SGNS}} = -\log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) $$

## 5.4. Stochastic Gradient Descent and Multi-line Weight Updates

### 5.4.1. Partial Derivatives of the Loss Function
To train our model, we initialize all coordinates in $W$ and $C$ to small, random numbers. We then optimize these coordinates using **Stochastic Gradient Descent (SGD)**. For each training step, we calculate the partial derivative of the loss function with respect to the active vectors, which tells us the direction of steepest ascent (the direction that increases loss). We then nudge the coordinates in the opposite direction (steepest descent) to minimize the loss.

Before deriving the vector updates, we must establish a key calculus helper using the chain rule. Let us find the derivative of the log-sigmoid function $\log \sigma(x)$ with respect to $x$:

$$egin{alignat*}{4}
&& \dfrac{d}{dx} \left[ \log \sigma(x) 
ight] &= \dfrac{1}{\sigma(x)} \cdot \dfrac{d}{dx}[\sigma(x)] && 	ext{Apply the chain rule for natural log} \
&& &= \dfrac{1}{\sigma(x)} \cdot \sigma(x)(1 - \sigma(x)) \quad && 	ext{Substitute the sigmoid derivative identity: } \sigma'(x) = \sigma(x)(1-\sigma(x)) \
&& &= 1 - \sigma(x) && 	ext{Cancel the scalar fraction } \sigma(x)
\end{alignat*}$$

### 5.4.2. Detailed Algebraic Derivations for Vector Updates
Using our calculus helper, we can now derive the exact gradient of our loss function with respect to the three active vectors in our training step: the target vector $\overrightarrow{w}$, the positive context vector $\overrightarrow{c}$, and any negative context vector $\overrightarrow{n}_i$.

#### Derivation 1: Gradient with respect to the Target Vector $\overrightarrow{w}$
Since the target word $\overrightarrow{w}$ interacts with both the positive context word $\overrightarrow{c}$ and all $k$ negative context words $\overrightarrow{n}_j$, we must take the derivative across both terms of the loss function:

$$egin{alignat*}{4}
&& \dfrac{\partial L_{	ext{SGNS}}}{\partial \overrightarrow{w}} &= \dfrac{\partial}{\partial \overrightarrow{w}} \left[ -\log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) 
ight] && 	ext{Substitute loss function definition} \
&& &= -\dfrac{\partial}{\partial \overrightarrow{w}} \log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \dfrac{\partial}{\partial \overrightarrow{w}} \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) && 	ext{Apply sum rule for derivatives} \
&& &= -\left[ 1 - \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) 
ight] \overrightarrow{c} - \sum_{j=1}^k \left[ 1 - \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) 
ight] (-\overrightarrow{n}_j) \quad && 	ext{Apply chain rule and our log-sigmoid derivative helper} \
&& &= \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 
ight] \overrightarrow{c} + \sum_{j=1}^k \left[ 1 - \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) 
ight] \overrightarrow{n}_j && 	ext{Distribute negative signs} \
&& &= \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 
ight] \overrightarrow{c} + \sum_{j=1}^k \sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \overrightarrow{n}_j && 	ext{Apply the sigmoid identity: } 1 - \sigma(-x) = \sigma(x)
\end{alignat*}$$

This gradient has an incredibly beautiful, intuitive physical interpretation!
*   The term $\left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 
ight] \overrightarrow{c}$ represents the **attraction force** pulling the target vector $\overrightarrow{w}$ closer to the positive context vector $\overrightarrow{c}$. Since $\sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \le 1$, this scalar coefficient is always negative, meaning we subtract a component of $\overrightarrow{c}$ from the gradient, pulling $\overrightarrow{w}$ toward $\overrightarrow{c}$ during our subtraction-based descent step.
*   The term $\sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \overrightarrow{n}_j$ represents the **repulsion force** pushing the target vector $\overrightarrow{w}$ away from each negative noise vector $\overrightarrow{n}_j$. Since $\sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \ge 0$, this scalar coefficient is always positive, meaning we add a component of $\overrightarrow{n}_j$ to the gradient, pushing $\overrightarrow{w}$ away from $\overrightarrow{n}_j$ during descent.

#### Derivation 2: Gradient with respect to the Positive Context Vector $\overrightarrow{c}$
Since the positive context vector $\overrightarrow{c}$ only appears in the first term of our loss function, all other terms are treated as constants and vanish:

$$egin{alignat*}{4}
&& \dfrac{\partial L_{	ext{SGNS}}}{\partial \overrightarrow{c}} &= \dfrac{\partial}{\partial \overrightarrow{c}} \left[ -\log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) 
ight] && 	ext{Substitute loss function definition} \
&& &= -\dfrac{\partial}{\partial \overrightarrow{c}} \log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 0 && 	ext{Treat negative samples as constants} \
&& &= -\left[ 1 - \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) 
ight] \overrightarrow{w} && 	ext{Apply chain rule with respect to vector } \overrightarrow{c} \
&& &= \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 
ight] \overrightarrow{w} && 	ext{Distribute the negative sign}
\end{alignat*}$$

#### Derivation 3: Gradient with respect to a Specific Negative Context Vector $\overrightarrow{n}_i$
Similarly, when taking the partial derivative with respect to a specific negative context vector $\overrightarrow{n}_i$, the positive context term and all other negative terms in the summation act as constants and drop out:

$$egin{alignat*}{4}
&& \dfrac{\partial L_{	ext{SGNS}}}{\partial \overrightarrow{n}_i} &= \dfrac{\partial}{\partial \overrightarrow{n}_i} \left[ -\log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) 
ight] && 	ext{Substitute loss function definition} \
&& &= 0 - \dfrac{\partial}{\partial \overrightarrow{n}_i} \log \sigma(-\overrightarrow{n}_i \cdot \overrightarrow{w}) && 	ext{Treat positive and other negative terms as constants} \
&& &= -\left[ 1 - \sigma(-\overrightarrow{n}_i \cdot \overrightarrow{w}) 
ight] (-\overrightarrow{w}) && 	ext{Apply chain rule with respect to vector } \overrightarrow{n}_i \
&& &= \left[ 1 - \sigma(-\overrightarrow{n}_i \cdot \overrightarrow{w}) 
ight] \overrightarrow{w} && 	ext{Cancel the double negative signs} \
&& &= \sigma(\overrightarrow{n}_i \cdot \overrightarrow{w}) \overrightarrow{w} && 	ext{Apply the sigmoid identity: } 1 - \sigma(-x) = \sigma(x)
\end{alignat*}$$

#### Summary of Gradient Descent Weight Update Formulas
Using a learning rate hyperparameter $\eta > 0$ (typically in the range of $0.01$ to $0.025$), we update our coordinate vectors at the end of each training step by subtracting the calculated gradient:

$$ \overrightarrow{w} \leftarrow \overrightarrow{w} - \eta \dfrac{\partial L_{	ext{SGNS}}}{\partial \overrightarrow{w}} \implies \overrightarrow{w} \leftarrow \overrightarrow{w} - \eta \left( \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 
ight] \overrightarrow{c} + \sum_{j=1}^k \sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \overrightarrow{n}_j 
ight) $$

$$ \overrightarrow{c} \leftarrow \overrightarrow{c} - \eta \dfrac{\partial L_{	ext{SGNS}}}{\partial \overrightarrow{c}} \implies \overrightarrow{c} \leftarrow \overrightarrow{c} - \eta \left( \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 
ight] \overrightarrow{w} 
ight) $$

$$ \overrightarrow{n}_i \leftarrow \overrightarrow{n}_i - \eta \dfrac{\partial L_{	ext{SGNS}}}{\partial \overrightarrow{n}_i} \implies \overrightarrow{n}_i \leftarrow \overrightarrow{n}_i - \eta \left( \sigma(\overrightarrow{n}_i \cdot \overrightarrow{w}) \overrightarrow{w} 
ight) $$

### 5.4.3. Post-Training Processing
Once training has converged across multiple epochs over the entire corpus, we are left with our completed target matrix $W$ and context matrix $C$. In practice, NLP engineers use one of two strategies to produce the final word vectors:
1.  **Discard Context Weights:** Throw away the context matrix $C$ completely and use only the target vectors $\overrightarrow{w}_i$ from matrix $W$. This is the most common approach.
2.  **Vector Addition:** Sum the target and context vectors for each word ($ \overrightarrow{v}_i = \overrightarrow{w}_i + \overrightarrow{c}_i $). In some downstream semantic tasks, this combined vector provides a slightly smoother and more generalized representation.

## 5.5. Alternative Static Embeddings

While Word2Vec remains a landmark model, other static embedding algorithms introduce alternative learning paradigms.

### 5.5.1. FastText
Developed by researchers at Facebook, **FastText** is an extension of the Word2Vec skip-gram model that addresses a critical limitation: the **Out-of-Vocabulary (OOV)** problem.
*   **The OOV Problem:** In standard Word2Vec, if a word was not observed during training (e.g., a rare medical term, a spelling mistake, or a brand-new slang word like *unskibidi*), the model has no vector coordinate for it and is forced to map it to a generic `<UNK>` (unknown) token, completely losing its individual meaning.
*   **The Character n-gram Solution:** FastText solves this by representing each word as a bag of **character n-grams** plus the word itself. For example, using character trigrams ($n = 3$), the word *where* is represented by the sub-strings:
    $$ \langle wh, \,\, hye, \,\, ere, \,\, re
angle \quad 	ext{and the word itself } \langle where 
angle $$
*   **Vector Construction:** During training, FastText learns vector embeddings for all of these sub-strings. The final embedding for a word is computed as the **sum** of its character n-gram vectors. 
*   **Inductive Generalization:** If FastText encounters an unseen word like *unbelievably*, it can construct a highly accurate vector representation by summing the learned vectors of its constituent n-grams (such as *un-*, *believ-*, and *-ably*).

### 5.5.2. GloVe
Developed by Pennington et al. at Stanford in 2014, **GloVe (Global Vectors for Word Representation)** bridges the gap between count-based models (like PPMI) and prediction-based models (like Word2Vec).
*   **The Word2Vec Critique:** Word2Vec is a local sliding-window model, meaning it sweeps through the corpus and only learns from immediate, local context pairs. It does not leverage the vast, global co-occurrence statistics of the entire corpus simultaneously, which can lead to suboptimal training efficiency on massive datasets.
*   **The GloVe Solution:** GloVe operates directly on the global co-occurrence matrix $X$ of the entire corpus. It is built on a simple yet profound mathematical insight: the relationship between two words can be captured by looking at the **ratio of their co-occurrence probabilities** with a set of probe words.
*   *Example of Probability Ratios:* Suppose we want to capture the semantic difference between *ice* and *steam* using a probe word $k$:
    *   If $k = 	ext{solid}$: $P(	ext{solid}|	ext{ice})$ is high, while $P(	ext{solid}|	ext{steam})$ is low. The ratio $\dfrac{P(	ext{solid}|	ext{ice})}{P(	ext{solid}|	ext{steam})}$ will be very large (much greater than $1$).
    *   If $k = 	ext{gas}$: $P(	ext{gas}|	ext{ice})$ is low, while $P(	ext{gas}|	ext{steam})$ is high. The ratio will be very small (close to $0$).
    *   If $k = 	ext{water}$: Both probabilities are high, making the ratio close to $1$.
    *   If $k = 	ext{fashion}$: Both probabilities are low, making the ratio close to $1$.
*   **Optimization Objective:** GloVe trains its word vectors $\overrightarrow{w}_i$ and context vectors $\overrightarrow{w}'_j$ to directly match the logarithm of these global co-occurrence probabilities:
    $$ \overrightarrow{w}_i \cdot \overrightarrow{w}'_j + b_i + b'_j = \log X_{i,j} $$
    Where $b_i$ and $b'_j$ are word-specific bias terms. This allows GloVe to train incredibly fast on large corpora while capturing global, structural semantic dimensions.
