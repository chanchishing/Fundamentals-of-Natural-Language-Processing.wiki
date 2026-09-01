# Section 5: Word2Vec

Word2Vec represents a monumental shift in natural language processing, transitioning the field from static, count-based sparse representations (like TF-IDF and PPMI) and global matrix decompositions (like Latent Semantic Analysis) to prediction-based, gradient-driven representation learning. Developed by Mikolov et al. in 2013, Word2Vec is a framework that frames representation learning as a self-supervised classification problem. Rather than performing heavy, global matrix computations, Word2Vec processes a raw text corpus incrementally, updating word coordinates to maximize predictive accuracy.

## 5.1. Classification as a Paradigm for Embedding Learning

### 5.1.1. Self-Supervised Learning from Raw Text
The primary bottleneck in traditional machine learning is the requirement for massive, human-annotated training datasets. Word2Vec overcomes this bottleneck by utilizing **self-supervised learning**. 
*   **The Self-Supervised Concept:** Self-supervised learning is a paradigm where training labels are extracted automatically from the structure of the input data itself, completely eliminating the need for manual human annotation.
*   **The Pseudo-Task (Pretext Task):** Instead of trying to directly "learn meaning," the model is trained on a binary classification pretext task: predicting whether a given context word $c$ is likely to occur near a target word $w$. 
*   **Representation as a Byproduct:** We do not actually care about the classifier's ability to solve this binary prediction task. The magic of Word2Vec is that, to solve this predictive task successfully, the model is forced to learn dense, continuous coordinates (embeddings) that capture deep semantic and syntactic relationships. Once training is complete, the classifier itself is discarded, and the learned weights are extracted to serve as our word vectors.

> ### 💡 Conceptual Intuition: Proximity via Gravitational Updates
> Word2Vec operationalizes the **Distributional Hypothesis**: words used in similar contexts share meaning. But how does a simple binary classifier force static weights to encode semantics?
> 
> Think of gradient updates as a coordinate tug-of-war. Every time a target and context word naturally co-occur (e.g., *apricot* and *jam*), the gradient updates act as an **attraction force**, nudging their vector coordinates to point in the same direction to maximize their dot product. Conversely, when paired with random noise (e.g., *apricot* and *rudder*), the updates act as a **repulsion force**, pushing their coordinates apart.
> 
> Now, consider two synonyms, *apricot* and *peach*. They may never appear in the same sentence together. However, because they are semantically related, they are continuously paired with the **exact same context words** in your training corpus (such as *sweet*, *fruit*, and *delicious*). 
> 
> During training, *apricot* is continuously pulled closer to the coordinates of *sweet*, *fruit*, and *delicious*. Simultaneously, *peach* is pulled closer to those **exact same context vectors**. 
> 
> Because both fruit vectors are gravitationally pulled toward the same cluster of context vectors, they are mathematically forced to sit next to each other in the final dense vector space. Proximity in space becomes a direct mathematical proxy for similarity in meaning.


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

#### 5.3.2.1. The Log-Likelihood Transformation
Under the Skip-Gram with Negative Sampling (SGNS) architecture, we sliding a window of size $C$ over our text corpus. For a center target word represented by target vector $\overrightarrow{w}$, its actual neighbor context word represented by positive context vector $\overrightarrow{c}$, and $k$ randomly drawn negative noise words represented by negative context vectors $\overrightarrow{n}_1, \overrightarrow{n}_2, \dots, \overrightarrow{n}_k$, our probabilistic classifier aims to maximize the probability of true co-occurrences while maximizing the probability that the noise words do not co-occur.

Using the logistic sigmoid function $\sigma(x)$ to model individual pairwise probabilities, our dual objectives are:
1. **Maximize the positive class probability:** The likelihood that context word $c$ naturally occurs near target word $w$ is given by:

   $$P(+|w, c) = \sigma(\overrightarrow{c} \cdot \overrightarrow{w})$$

2. **Maximize the negative class probability:** The likelihood that a randomly sampled noise word $n_j$ does not co-occur near target word $w$ is given by:

   $$P(-|w, n_j) = \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w})$$

Assuming that each negative sample is drawn independently from the unigram noise distribution, the conditional independence assumption allows us to express our joint probabilistic objective as a product of these individual terms:

$$ \text{Objective} = P(+|w, c) \times \prod_{j=1}^k P(-|w, n_j) = \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \prod_{j=1}^k \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) $$

In machine learning and statistical modeling, optimizing a product of probabilities is highly problematic for two major reasons:
* **Numerical Underflow:** Multiplying together many small fractional probabilities (each bounded in the range $[0, 1]$) causes the product to collapse exponentially fast toward zero, exceeding the floating-point precision of computational systems.
* **Algebraic Complexity:** Computing derivatives of long products requires a massive chain of product-rule evaluations, which is computationally expensive and difficult to parallelize.

To solve this, we apply a natural logarithm ($\log$) to our objective function. Because the logarithm is a strictly monotonically increasing transformation, maximizing the log of a function is mathematically identical to maximizing the function itself. The logarithm elegantly converts the product into an additive sum:

$$ \log(\text{Objective}) = \log~\sigma(\overrightarrow{c} \cdot \overrightarrow{w}) + \sum_{j=1}^k \log~\sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) $$

#### 5.3.2.2. The Loss Minimization Objective
While probabilistic theory frames learning as *maximizing likelihood*, standard gradient-based optimization algorithms (such as Stochastic Gradient Descent) are architected to *minimize a loss function*. 

To align our probabilistic goal with gradient descent mechanics, we multiply our log-likelihood objective by $-1$. This defines our final **SGNS Loss Function ($L_{\text{SGNS}}$)** for a single training step, which we seek to minimize:

$$ L_{\text{SGNS}} = -\log~\sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log~\sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) $$

This loss function represents our error for a single center-context window: minimizing $L_{\text{SGNS}}$ forces the dot product similarity $\overrightarrow{c} \cdot \overrightarrow{w}$ of actual neighbors to become large and positive (maximizing positive probability), while simultaneously pushing the dot products $\overrightarrow{n}_j \cdot \overrightarrow{w}$ of noise words to become large and negative (maximizing negative probability).

## 5.4. Stochastic Gradient Descent and Multi-line Weight Updates

### 5.4.1. Partial Derivatives of the Loss Function
To train our Word2Vec embeddings, we initialize all coordinates in the target matrix $W$ and context matrix $C$ to small, random values. We then iteratively sweep through our corpus, optimizing these coordinates using **Stochastic Gradient Descent (SGD)**. 

At each training step, we compute the partial derivative of our loss function $L_{\text{SGNS}}$ with respect to each of our active vectors. These partial derivatives calculate the gradient—the direction of steepest ascent in our error space. By subtracting this gradient scaled by a learning rate, we nudge our vector coordinates in the opposite direction (steepest descent) to minimize overall loss.

Before deriving our full vector updates, we must establish a key calculus helper using the chain rule. Recall that the derivative of the sigmoid function is given by the identity:

$$ \sigma'(x) = \sigma(x)(1 - \sigma(x)) $$

Let us evaluate the derivative of the log-sigmoid function $\log \sigma(x)$ with respect to its input $x$:

$$\begin{alignat*}{4}
&& \dfrac{d}{dx} \left[ \log~\sigma(x) \right] &= \dfrac{1}{\sigma(x)} \cdot \dfrac{d}{dx}[\sigma(x)] && \text{Apply the chain rule for the natural logarithm} \\
&& &= \dfrac{1}{\sigma(x)} \cdot \sigma(x)(1 - \sigma(x)) \quad && \text{Substitute the sigmoid derivative identity: } \sigma'(x) = \sigma(x)(1-\sigma(x)) \\
&& &= 1 - \sigma(x) && \text{Cancel the scalar fraction } \sigma(x) \\
\end{alignat*}$$

This simple result—that the derivative of $\log~\sigma(x)$ simplifies beautifully to the complement $1 - \sigma(x)$ — will serve as the foundational building block for our multi-line vector derivations.

### 5.4.2. Detailed Algebraic Derivations for Vector Updates
Using our calculus helper, we now derive the exact gradient of our loss function $L_{\text{SGNS}}$ with respect to the three active vectors: the target vector $\overrightarrow{w}$, the positive context vector $\overrightarrow{c}$, and any specific negative context vector $\overrightarrow{n}_i$.

#### Derivation 1: Gradient with respect to the Target Vector $\overrightarrow{w}$
Because the target word $\overrightarrow{w}$ interacts with both the positive context word $\overrightarrow{c}$ (in the first term) and all $k$ negative context words $\overrightarrow{n}_j$ (in the second term's summation), we must differentiate across both terms of the loss function:

$$\begin{alignat*}{4}
&& \dfrac{\partial L_{\text{SGNS}}}{\partial \overrightarrow{w}} &= \dfrac{\partial}{\partial \overrightarrow{w}} \left[ -\log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) \right] && \text{Substitute the loss function definition} \\
&& &= -\dfrac{\partial}{\partial \overrightarrow{w}} \log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \dfrac{\partial}{\partial \overrightarrow{w}} \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) && \text{Apply the sum rule for vector differentiation} \\
&& &= -\left[ 1 - \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \right] \dfrac{\partial}{\partial \overrightarrow{w}} (\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \left[ 1 - \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) \right] \dfrac{\partial}{\partial \overrightarrow{w}} (-\overrightarrow{n}_j \cdot \overrightarrow{w}) \quad && \text{Apply chain rule and our log-sigmoid helper} \\
&& &= -\left[ 1 - \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \right] \overrightarrow{c} - \sum_{j=1}^k \left[ 1 - \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) \right] (-\overrightarrow{n}_j) && \because \dfrac{\partial}{\partial \overrightarrow{w}} (\overrightarrow{u} \cdot \overrightarrow{w}) = \overrightarrow{u} \\
&& &= \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 \right] \overrightarrow{c} + \sum_{j=1}^k \left[ 1 - \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) \right] \overrightarrow{n}_j && \text{Distribute the negative signs} \\
&& &= \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 \right] \overrightarrow{c} + \sum_{j=1}^k \sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \overrightarrow{n}_j && \because 1 - \sigma(-x) = \sigma(x) \text{ (Sigmoid Symmetry Identity)} \\
\end{alignat*}$$

**Linguistic and Physical Intuition of the Forces:**
This derived gradient represents a beautiful balance of coordinate-shifting forces acting on the target vector $\overrightarrow{w}$:
*   **The Attraction Force:** The term $\left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 \right] \overrightarrow{c}$ represents an attraction pulling the target vector $\overrightarrow{w}$ closer to the positive context vector $\overrightarrow{c}$. Because the sigmoid output is bounded as $\sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \le 1$, this scalar coefficient is always negative or zero. During our subtraction-based gradient descent step, subtracting this negative value adds a positive component of $\overrightarrow{c}$ directly to $\overrightarrow{w}$, shifting its coordinates closer to $\overrightarrow{c}$.
*   **The Repulsion Force:** The term $\sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \overrightarrow{n}_j$ represents a repulsion pushing the target vector $\overrightarrow{w}$ away from each negative noise vector $\overrightarrow{n}_j$. Since $\sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \ge 0$, this scalar coefficient is always positive. Subtracting this positive value during descent pushes the coordinates of $\overrightarrow{w}$ directly away from $\overrightarrow{n}_j$.

#### Derivation 2: Gradient with respect to the Positive Context Vector $\overrightarrow{c}$
Since the positive context vector $\overrightarrow{c}$ only appears in the first term of our loss function, the negative noise terms act as constants and drop out under differentiation:

$$\begin{alignat*}{4}
&& \dfrac{\partial L_{\text{SGNS}}}{\partial \overrightarrow{c}} &= \dfrac{\partial}{\partial \overrightarrow{c}} \left[ -\log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) \right] && \text{Substitute the loss function definition} \\
&& &= -\dfrac{\partial}{\partial \overrightarrow{c}} \log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 0 && \text{Treat negative noise terms as constants} \\
&& &= -\left[ 1 - \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \right] \dfrac{\partial}{\partial \overrightarrow{c}} (\overrightarrow{c} \cdot \overrightarrow{w}) && \text{Apply the chain rule and our log-sigmoid helper} \\
&& &= -\left[ 1 - \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \right] \overrightarrow{w} && \because \dfrac{\partial}{\partial \overrightarrow{c}} (\overrightarrow{c} \cdot \overrightarrow{w}) = \overrightarrow{w} \\
&& &= \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 \right] \overrightarrow{w} && \text{Distribute the negative sign} \\
\end{alignat*}$$

This gradient update scales with the error of our positive prediction. If our classifier is already highly confident that $\overrightarrow{c}$ and $\overrightarrow{w}$ are neighbors (i.e., $\sigma(\overrightarrow{c} \cdot \overrightarrow{w}) \approx 1$), the scalar coefficient approaches $0$, resulting in virtually no update. If the classifier is incorrect (similarity is low), the update is large, pulling $\overrightarrow{c}$ closer to $\overrightarrow{w}$.

#### Derivation 3: Gradient with respect to a Specific Negative Context Vector $\overrightarrow{n}_i$
When taking the partial derivative with respect to a specific negative context vector $\overrightarrow{n}_i$, the positive context term and all other negative terms in the summation act as constants and drop out:

$$\begin{alignat*}{4}
&& \dfrac{\partial L_{\text{SGNS}}}{\partial \overrightarrow{n}_i} &= \dfrac{\partial}{\partial \overrightarrow{n}_i} \left[ -\log \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - \sum_{j=1}^k \log \sigma(-\overrightarrow{n}_j \cdot \overrightarrow{w}) \right] && \text{Substitute the loss function definition} \\
&& &= 0 - \dfrac{\partial}{\partial \overrightarrow{n}_i} \log \sigma(-\overrightarrow{n}_i \cdot \overrightarrow{w}) && \text{Treat positive and other negative terms as constants} \\
&& &= -\left[ 1 - \sigma(-\overrightarrow{n}_i \cdot \overrightarrow{w}) \right] \dfrac{\partial}{\partial \overrightarrow{n}_i} (-\overrightarrow{n}_i \cdot \overrightarrow{w}) && \text{Apply the chain rule and our log-sigmoid helper} \\
&& &= -\left[ 1 - \sigma(-\overrightarrow{n}_i \cdot \overrightarrow{w}) \right] (-\overrightarrow{w}) && \because \dfrac{\partial}{\partial \overrightarrow{n}_i} (-\overrightarrow{n}_i \cdot \overrightarrow{w}) = -\overrightarrow{w} \\
&& &= \left[ 1 - \sigma(-\overrightarrow{n}_i \cdot \overrightarrow{w}) \right] \overrightarrow{w} && \text{Cancel the double negative signs} \\
&& &= \sigma(\overrightarrow{n}_i \cdot \overrightarrow{w}) \overrightarrow{w} && \because 1 - \sigma(-x) = \sigma(x) \text{ (Sigmoid Symmetry Identity)} \\
\end{alignat*}$$

This gradient update pushes the negative noise vector $\overrightarrow{n}_i$ directly away from the target vector $\overrightarrow{w}$. If the classifier correctly assigns a low similarity to this noise pairing (i.e., $\sigma(\overrightarrow{n}_i \cdot \overrightarrow{w}) \approx 0$), the gradient approaches $0$, and no unnecessary update occurs.

#### Summary of Gradient Descent Weight Update Formulas
Using a learning rate hyperparameter $\eta > 0$ (typically in the range of $0.01$ to $0.025$), we update our coordinate vectors at the end of each training step by subtracting the calculated gradient:

$$ \overrightarrow{w} \leftarrow \overrightarrow{w} - \eta \dfrac{\partial L_{\text{SGNS}}}{\partial \overrightarrow{w}} \implies \overrightarrow{w} \leftarrow \overrightarrow{w} - \eta \left( \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 \right] \overrightarrow{c} + \sum_{j=1}^k \sigma(\overrightarrow{n}_j \cdot \overrightarrow{w}) \overrightarrow{n}_j \right) $$

$$ \overrightarrow{c} \leftarrow \overrightarrow{c} - \eta \dfrac{\partial L_{\text{SGNS}}}{\partial \overrightarrow{c}} \implies \overrightarrow{c} \leftarrow \overrightarrow{c} - \eta \left( \left[ \sigma(\overrightarrow{c} \cdot \overrightarrow{w}) - 1 \right] \overrightarrow{w} \right) $$

$$ \overrightarrow{n}_i \leftarrow \overrightarrow{n}_i - \eta \dfrac{\partial L_{\text{SGNS}}}{\partial \overrightarrow{n}_i} \implies \overrightarrow{n}_i \leftarrow \overrightarrow{n}_i - \eta \left( \sigma(\overrightarrow{n}_i \cdot \overrightarrow{w}) \overrightarrow{w} \right) $$

### 5.4.3. Post-Training Processing
Once training has converged across multiple epochs, we are left with our completed target matrix $W$ and context matrix $C$. Because we maintain separate embeddings for target and context roles, we must decide how to represent each word in downstream tasks:
1. **Discard Context Weights:** We discard the context matrix $C$ entirely and use only the target vectors $\overrightarrow{w}_i$ from matrix $W$. This is the standard, most common approach in practical NLP applications.
2. **Vector Addition:** We sum the target and context vectors for each word to produce our final representation:

   $$\overrightarrow{v}_i = \overrightarrow{w}_i + \overrightarrow{c}_i$$

   Empirically, this addition-based pooling acts as a regularizer, combining the target and context characteristics of each word to produce a slightly smoother, more robust vector representation.

## 5.5. Alternative Static Embeddings

### 5.5.1. FastText
While Word2Vec is computationally simple and powerful, it suffers from two major limitations: the **Out-of-Vocabulary (OOV)** problem, and poor generalization on morphologically rich languages (like Finnish or Turkish).

Developed by Bojanowski et al. at Facebook in 2017, **FastText** is an extension of the Word2Vec skip-gram model that solves these limitations by representing words as a bag of **character n-grams**.
*   **The Character n-gram Representation:** FastText adds special boundary symbols `\langle` and `\rangle` to each word to capture prefixes and suffixes, and then extracts all character n-grams of length $n$.
*   *Example of Character n-grams:* For $n = 3$ (character trigrams), the word *where* is represented by the sequence of sub-strings:

    $$\langle wh, \,\, hye, \,\, ere, \,\, re\rangle \quad \text{and the word itself } \langle where \rangle$$

*   **Vector Construction:** During training, FastText maintains separate embedding weights for every sub-string n-gram in the corpus. The final vector representation for any word is computed as the **sum** of its constituent character n-gram vectors.
*   **Inductive Generalization to Unseen Words:** If FastText encounters an unseen word at test time (e.g., *unbelievably*), it does not collapse to a generic `<UNK>` token. Instead, it splits the unseen word into its constituent character n-grams (such as *un-*, *believ-*, and *-ably*) and sums their learned vectors. This allows the model to produce highly accurate, robust representations for out-of-vocabulary terms and spelling mistakes.

### 5.5.2. GloVe
Developed by Pennington et al. at Stanford in 2014, **GloVe (Global Vectors for Word Representation)** bridges the gap between traditional global count-based models (like PPMI) and local prediction-based models (like Word2Vec).

*   **The Local Window Critique:** Word2Vec relies on a sliding local window, sweeping across the text sequentially. This means it only updates weights based on local co-occurrences, ignoring the global statistical properties of the entire corpus simultaneously. This makes it computationally inefficient on massive web-scale datasets.
*   **The GloVe Solution:** GloVe operates directly on the global, corpus-wide word-word co-occurrence matrix $X$, where $X_{i,j}$ records the total number of times word $i$ co-occurs near word $j$ across the entire corpus.
*   **Ratios of Co-occurrence Probabilities:** The fundamental mathematical insight of GloVe is that the true semantic relationship between two words (e.g., $i = \text{ice}$ and $j = \text{steam}$) is best captured by looking at the **ratio of their co-occurrence probabilities** with a set of probe words $k$. Let $P(k|w)$ represent the probability of probe word $k$ co-occurring with word $w$ (calculated as $\dfrac{X_{w,k}}{\sum\limits_{m} X_{w,m}}$):

| Probe Word $k$ | $P(k \mid \text{ice})$ | $P(k \mid \text{steam})$ | Ratio $\dfrac{P(k \mid \text{ice})}{P(k \mid \text{steam})}$ | Semantic Implications |
| :--- | :---: | :---: | :---: | :--- |
| **solid** | Large | Small | **Very Large** ($>1$) | Closely associated with *ice*, not *steam* |
| **gas** | Small | Large | **Very Small** ($<1$) | Closely associated with *steam*, not *ice* |
| **water** | Large | Large | **Close to $1$** | Associated equally with both |
| **fashion** | Small | Small | **Close to $1$** | Completely unrelated to both |

*   **The Optimization Objective:** GloVe forces the dot product of word vectors $\overrightarrow{w}_i$ and context vectors $\overrightarrow{w}'_j$ to directly match the logarithm of their global co-occurrence count:

$$\overrightarrow{w}\_i \cdot \overrightarrow{w}'\_j + b_i + b'_j = \log X_{i,j}$$

  Where $b_i$ and $b'_j$ are word-specific bias terms. This objective allows GloVe to train incredibly fast on massive datasets, capturing both global, corpus-wide statistical dimensions and fine-grained relational syntax.

