# 1: Introduction to Vector Semantics

## 1.1. Foundations of Word Meaning

### 1.1.1. Lemmas, Senses, and Wordforms
In computational linguistics and lexical semantics, it is critical to distinguish between different representations of a word. A **lemma** (also known as the **citation form**) is the grammatical heading under which a word is defined in a dictionary. For example, *sing* is the lemma for its inflected variants *sing, sang, sung, sings, singing*. In many languages, such as Spanish, the infinitive form serves as the lemma (e.g., *dormir* is the lemma for the inflected *duermes*). In contrast, a **wordform** refers to the exact, inflected physical string of characters as it appears in running text (such as *mice* or *sung*).

A single lemma can have multiple distinct, coherent meanings associated with it. Each of these individual meanings is called a **word sense**. For example, the lemma *mouse* can represent:
1. any of numerous small rodents...
2. a hand-operated device that controls a cursor...

When a word has multiple senses, it is considered **polysemous**. Uncovering which specific sense is intended in a given context is the task of **Word Sense Disambiguation (WSD)**.

### 1.1.2. The Logical View of Meaning and Wittgenstein's Critique
The question of how to represent a sense computationally has challenged researchers since Plato. The classical, **logical view of meaning** proposes that we can define a concept by laying out a set of **necessary and sufficient conditions** (features) that an object must satisfy to belong to a category. 
* *Example of the Logical View:* A *triangle* can be defined mathematically as any polygon with three sides and three vertices. This definition is absolute and logical: if an object meets these conditions, it is a triangle; if it does not, it is not.

However, philosopher Ludwig Wittgenstein famously critiqued this rigid approach by analyzing the word *game* in all its uses. He asked: is it possible to come up with a logical set of conditions for something to be a game that covers all the uses we see (such as board games, card games, Olympic games, video games, etc.)?
* If we define a game as an activity involving "competition," what about solitary video games or card games?
* If we define it as involving "skills," what about purely luck-based games?
* If we reduce the definition to just an "activity," it becomes too broad and fails to exclude non-games.

Wittgenstein proposed that words do not have rigid, logical definitions. Instead, they share **family resemblances**—overlapping clusters of features such as amusement, competition, strategy, and chance. No single feature is common to all, yet they are tied together in a network of local similarities.

## 1.2. Word Relations and Lexical Semantics

### 1.2.1. Synonymy and the Principle of Contrast
When two distinct words share an identical or nearly identical sense, they are considered **synonyms** (e.g., *couch* and *sofa*, *car* and *automobile*, *filbert* and *hazelnut*). Formally, two words are synonyms if they are substitutable for one another in any sentence without changing the truth conditions of that sentence—the situations in which the sentence would be true.

However, perfect synonymy is extremely rare in natural language. Even words like *water* and *H2O* or *automobile* and *car* carry different meanings related to register, genre, and audience. *H2O* is appropriate in a scientific paper but completely unnatural in a hiking guide.

Linguists capture this phenomenon using the **Principle of Contrast**, which asserts that any difference in linguistic form is always associated with some difference in meaning. Therefore, synonymy in NLP is almost always approximate.

### 1.2.2. Antonymy and Oppositions
**Antonyms** are words that express opposite meanings (such as *hot* and *cold*, *light* and *heavy*). We can categorize these into two major types:
1. **Scale-based Oppositions:** Words that specify opposite ends of an implied continuous scale (e.g., *fast* and *slow*, *loud* and *soft*).
2. **Action-based Reversals:** Words that describe an action and its subsequent undoing or reversal (e.g., *enter* and *exit*, *break* and *repair*).

### 1.2.3. Taxonomic Relations, Part-Whole Relations, and Conceptual Frames
Senses are organized in systemic semantic networks:
* **Taxonomic Relations (Hyponymy/Hypernymy):** An "IS-A" hierarchical relationship. A *truck* is a hyponym of *vehicle* (hypernym).
* **Part-Whole Relations (Meronymy):** A structure where one concept is a component of another. A *leg* is a meronym of *table*.
* **Conceptual Frames:** Highly productive sets of words that are defined collectively by their relationship to a common, real-world event or scenario.
  * *The Commercial Transaction Frame* defines the relationships among *buy*, *sell*, *cost*, *merchant*, and *product*.
  * *The Public Transportation Frame* defines the relationships among *fare*, *route*, *arrival*, *schedule*, and *station*.

### 1.2.4. Affect and Connotation
Words carry emotional associations or stances, referred to as **affect** or **connotation**. This goes beyond literal definitions. For example, calling someone *thrifty* expresses a positive evaluation, whereas calling them *cheap* expresses a negative evaluation for the exact same behavior. This distinction is critical for applications like sentiment analysis.

Psychologist Charles Osgood and colleagues (1957) discovered that human affective response to words can be represented along three universal, continuous dimensions:
1. **Valence:** The pleasantness of the stimulus (e.g., *happy* is high valence; *annoyed* is low).
2. **Arousal:** The intensity of the emotion provoked (e.g., *excited* is high arousal; *calm* is low).
3. **Dominance:** The degree of control or power exerted (e.g., *courageous* is high dominance; *awed* is low).

By assigning a score to a word along these three dimensions, we can represent its affective meaning mathematically as a coordinate vector in a three-dimensional space:

$$ \overrightarrow{a} = [v, r, d] $$

Where:
* $v$ represents the valence score.
* $r$ represents the arousal score.
* $d$ represents the dominance score.

For example, using Osgood's original scales, we can represent the word *heartbreak* as a vector:

$$ \overrightarrow{\text{heartbreak}} = [2.5, 5.7, 3.6] $$

This revolutionary psychological model was the very first expression of representing word meanings as points in a multi-dimensional space, laying the groundwork for vector semantics.

## 1.3. The Distributional Hypothesis

### 1.3.1. Theoretical Roots (Harris, Firth, Wittgenstein)
Instead of relying on dictionaries or static definitions, computational models of meaning rely on the **Distributional Hypothesis**. Formulated in the 1950s by linguists like Zellig Harris (1954), J.R. Firth (1957), and Joos (1950), and supported by Wittgenstein's philosophy that "the meaning of a word is its use in the language," the hypothesis states:
> **Words that occur in similar contexts tend to have similar meanings.**

As Firth famously summarized: *"You shall know a word by the company it keeps."*

### 1.3.2. Context and the Neighborhood Principle
To understand the power of context, imagine encountering a word you have never seen before, such as *ongchoi* (a borrowing from Cantonese):
1. *Ongchoi* is delicious sautéed with **garlic**.
2. *Ongchoi* is superb over **rice**.
3. ... *ongchoi* **leaves** with salty **sauces** ...

Even without a dictionary, you can infer that *ongchoi* is an edible green vegetable. You know this because you have previously seen words like *spinach, chard*, and *collard greens* co-occurring in the exact same contexts (with *garlic*, *rice*, *leaves*, *delicious*, and *salty*). Because *ongchoi* keeps the same "company" (lives in the same linguistic neighborhood) as these known vegetables, it must have a similar meaning.

## 1.4. Vector Semantics Intuition

### 1.4.1. Words as Points in High-Dimensional Space
**Vector Semantics** operationalizes the distributional hypothesis by representing every word as a point—a vector of numerical values—in a multi-dimensional space.
* Words that have similar or highly related meanings are positioned close to one another in this space.
* Words with unrelated meanings are positioned far apart.
* The direction of travel between points can reveal the semantic relationships between words (e.g., the vector difference from *apple* to *tree* represents the relationship "grows on").

### 1.4.2. Sparse vs. Dense Representation Paradigms
Historically, vector semantics has been implemented using two distinct paradigms:
1. **Sparse Vector Representations:**
   * Built directly from counting co-occurrences in corpora (e.g., term-document matrices).
   * The dimensions are highly transparent and correspond to specific words or contexts in the vocabulary.
   * They are very **long** (dimension size is the vocabulary size $|V|$, typically 10,000 to 50,000) and **sparse** (mostly filled with zeros, since most words do not occur in the context of most other words).
2. **Dense Vector Representations (Embeddings):**
   * Learned either via advanced matrix decomposition (e.g., Singular Value Decomposition in LSA) or through self-supervised predictive classifiers (e.g., Word2Vec).
   * They are very **short** (typically 50 to 1000 dimensions) and **dense** (every dimension is a real-valued number, which can be negative).
   * Individual dimensions do not have an explicit human-interpretable meaning; meaning is encoded globally across all dimensions.
   * Dense representations are far more effective for NLP because they represent words in a compressed space, requiring fewer weights for downstream models to learn, and better capturing synonymy by mapping synonyms to overlapping dense neighborhoods rather than distinct, orthogonal sparse dimensions.

# 2: Sparse Vector Representations - TF-IDF & Cosine Similarity Foundations

## 2.1. The Term-Document Matrix

### 2.1.1. Structuring Vocabulary and Document Collections
In the original vector space model of information retrieval—pioneered by Gerard Salton and his colleagues in the 1970s as part of the SMART system—documents and words are mapped into high-dimensional geometric spaces. This structural framework begins with:
1. A **collection of documents** (which can range from sentences and paragraphs to entire plays or books, depending on the application).
2. A **vocabulary** of unique words extracted from across the collection.

We can organize these elements into a **term-document matrix**, a rectangular matrix $X$ of size $|V| \times N$ where:
* $|V|$ is the size of the vocabulary (the rows of the matrix).
* $N$ is the total number of documents in the collection (the columns of the matrix).
* Each cell $X_{t,d}$ represents the raw frequency count of word $t$ occurring in document $d$.

Because most documents only contain a tiny fraction of the entire vocabulary, a raw term-document matrix is naturally **extremely sparse**, meaning the vast majority of its cells are filled with zeros.

### 2.1.2. Spatial Visualization of Document Vectors
The term-document matrix allows us to represent both terms and documents as vectors in a shared geometric space:
* **Word Vectors (Rows):** Each word $t$ is represented as an $N$-dimensional vector whose coordinates correspond to its counts across the $N$ documents.
* **Document Vectors (Columns):** Each document $d$ is represented as a $|V|$-dimensional vector whose coordinates correspond to the counts of each vocabulary word within that document.

To build intuition, consider a subset of Shakespeare's plays with a $4 \times 4$ term-document matrix containing four words across four plays:

| Word | *As You Like It* | *Twelfth Night* | *Julius Caesar* | *Henry V* |
| :--- | :---: | :---: | :---: | :---: |
| **battle** | 1 | 0 | 7 | 13 |
| **good** | 114 | 80 | 62 | 89 |
| **fool** | 36 | 58 | 1 | 4 |
| **wit** | 20 | 15 | 2 | 3 |

If we project these 4-dimensional document vectors onto a 2-dimensional coordinate space by selecting only the dimensions corresponding to the words *battle* and *fool*, we can visualize their spatial distribution:

* The comedies (*As You Like It* and *Twelfth Night*) cluster together because they have high values along the *fool* dimension and very low values along the *battle* dimension.
* The histories (*Julius Caesar* and *Henry V*) cluster together because they have high values along the *battle* dimension and very low values along the *fool* dimension.

Thus, documents with similar thematic patterns naturally sit closer together in the coordinate space.

## 2.2. Measuring Vector Similarity & Length Normalization

### 2.2.1. Euclidean Distance: Geometric Formulation and Limitations
To quantify how similar two vectors are, we need a mathematical metric. The most direct geometric measure is the **Euclidean distance**, which represents the physical length of the line segment connecting two points in space.

Using the multi-dimensional Pythagorean theorem, the Euclidean distance $d$ between two vectors $\overrightarrow{v}$ and $\overrightarrow{w}$ in an $N$-dimensional space is defined as:

$$ d(\overrightarrow{v}, \overrightarrow{w}) = \sqrt{\sum_{i=1}^N (v_i - w_i)^2} $$

The **length** (or **L2 norm**) of a single vector $\overrightarrow{v}$ represents its distance from the origin $(0, 0, \dots, 0)$, computed as:

$$ |\overrightarrow{v}| = \sqrt{\sum_{i=1}^N v_i^2} $$

#### Limitations of Euclidean Distance:
Although Euclidean distance is geometrically intuitive, it is highly sensitive to the **absolute magnitudes** of the coordinates rather than the **underlying pattern of usage**. 
* For example, the word *good* appears frequently across all Shakespearian plays. It has high frequency counts regardless of whether the play is a comedy or a history.
* Consequently, its vector length is extremely long, positioning it far away from all other words in the space.
* If we measure distance from *fool* to *good*, the Euclidean distance is dominated by the massive frequency of *good*, making them appear highly dissimilar even though they co-occur extensively.
* Similarly, a long document and a short document covering the exact same topic will have highly discrepant word counts, resulting in a large Euclidean distance despite their semantic similarity.

### 2.2.2. Dot Product (Inner Product): Overlap and Frequency Bias
An alternative similarity metric is the **dot product** (or **inner product**), which computes the sum of the products of corresponding dimensions:

$$ \text{dot\\_product}(\overrightarrow{v}, \overrightarrow{w}) = \overrightarrow{v} \cdot \overrightarrow{w} = \sum\limits\_{i=1}^N v_i w_i $$

The dot product acts as a similarity metric because it multiplies corresponding coordinates:
* If both vectors have large positive values along a dimension, the product is highly positive, increasing similarity.
* If there is zero overlap between two dimensions (i.e., one or both have a coordinate of $0$), the product is $0$. Vectors with zero overlap are geometrically **orthogonal** (at a $90^\circ$ angle to each other), indicating completely unrelated meanings across those dimensions.

#### Frequency Bias of Dot Product:
Like Euclidean distance, the raw dot product is heavily biased by **vector length**. Frequent words or long documents have longer vectors with much larger values in their dimensions. Because of this, multiplying their coordinates automatically yields a much higher dot product, making frequent words appear artificially similar to everything.

### 2.2.3. The Cosine Similarity Metric: Solving the Frequency Problem
To resolve these frequency and length biases, we must normalize the dot product by dividing it by the product of the lengths of both vectors. This mathematically removes the effect of vector magnitudes, focusing entirely on the **direction** of the vectors in space.

This normalized dot product corresponds to the **cosine of the angle** $\theta$ between the two vectors, defined as:

$$ \text{cosine}(\overrightarrow{v}, \overrightarrow{w}) = \dfrac{\overrightarrow{v} \cdot \overrightarrow{w}}{|\overrightarrow{v}| |\overrightarrow{w}|} = \dfrac{\sum\limits_{i=1}^N v_i w_i}{\sqrt{\sum\limits_{i=1}^N v_i^2} \sqrt{\sum\limits_{i=1}^N w_i^2}} $$

Since word counts are non-negative, the raw cosine values range from $0$ (for completely orthogonal vectors with no overlapping words) to $1$ (for vectors pointing in the exact same direction, indicating identical usage profiles). 

*Note for Implementation:* Practical packages like SciPy and Scikit-Learn distinguish between **cosine similarity** and **cosine distance**. Cosine distance is defined as:

$$ \text{cosine\\_distance}(\overrightarrow{v}, \overrightarrow{w}) = 1 - \text{cosine}(\overrightarrow{v}, \overrightarrow{w}) $$

Unlike cosine similarity, a smaller cosine distance indicates higher similarity.

### 2.2.4. Unit Vectors and Pre-Normalization
A elegant way to understand cosine similarity is through **unit vectors**. A unit vector is a vector whose geometric length is exactly $1$. We can pre-normalize any vector $\overrightarrow{a}$ to transform it into a unit vector $\overrightarrow{u}_a$ by dividing it by its L2 norm:

$$ \overrightarrow{u}_a = \dfrac{\overrightarrow{a}}{|\overrightarrow{a}|} $$

For any two pre-normalized unit vectors $\overrightarrow{u}_v$ and $\overrightarrow{u}_w$, the cosine similarity is mathematically identical to their simple dot product:

$$
\begin{alignat*}{4}
&& \text{cosine}(\overrightarrow{v}, \overrightarrow{w}) &= \dfrac{\overrightarrow{v} \cdot \overrightarrow{w}}{|\overrightarrow{v}| |\overrightarrow{w}|} && \\
&& &= \left( \dfrac{\overrightarrow{v}}{|\overrightarrow{v}|} \right) \cdot \left( \dfrac{\overrightarrow{w}}{|\overrightarrow{w}|} \right) && \text{Distribute denominators into the dot product} \\
&& &= \overrightarrow{u}_v \cdot \overrightarrow{u}_w && \text{Substitute unit vectors } \overrightarrow{u}_v = \dfrac{\overrightarrow{v}}{|\overrightarrow{v}|} \text{ and } \overrightarrow{u}_w = \dfrac{\overrightarrow{w}}{|\overrightarrow{w}|} \\
\end{alignat*}
$$

This properties simplifies downstream computational pipelines, as we can pre-normalize all word vectors and then perform incredibly fast similarity computations using simple dot products.

### 2.2.5. Step-by-Step Numerical Walkthrough
To make the cosine similarity metric concrete, let's walk through a complete numerical calculation using a 3D word-context space where the dimensions correspond to the context words *pie*, *data*, and *computer*.

Suppose we have the following raw co-occurrence counts:

| Target Word | *pie* ($d_1$) | *data* ($d_2$) | *computer* ($d_3$) |
| :--- | :---: | :---: | :---: |
| **cherry** | 442 | 8 | 2 |
| **digital** | 5 | 1683 | 1670 |
| **information** | 5 | 3982 | 3325 |

These yield the three coordinate vectors:
* $\overrightarrow{\text{cherry}} = [442, 8, 2]$
* $\overrightarrow{\text{digital}} = [5, 1683, 1670]$
* $\overrightarrow{\text{information}} = [5, 3982, 3325]$

#### Step 1: Compute Vector Lengths (L2 Norms)
First, we calculate the geometric length of each vector:

$$
\begin{alignat*}{4}
&& |\overrightarrow{\text{cherry}}| &= \sqrt{442^2 + 8^2 + 2^2} && \\
&& &= \sqrt{195364 + 64 + 4} && \\
&& &= \sqrt{195432} && \\
&& &\approx 442.077 && \\
\end{alignat*}
$$

$$
\begin{alignat*}{4}
&& |\overrightarrow{\text{digital}}| &= \sqrt{5^2 + 1683^2 + 1670^2} && \\
&& &= \sqrt{25 + 2832489 + 2788900} && \\
&& &= \sqrt{5621414} && \\
&& &\approx 2370.952 && \\
\end{alignat*}
$$

$$
\begin{alignat*}{4}
&& |\overrightarrow{\text{information}}| &= \sqrt{5^2 + 3982^2 + 3325^2} && \\
&& &= \sqrt{25 + 15856324 + 11055625} && \\
&& &= \sqrt{26911974} && \\
&& &\approx 5187.675 && \\
\end{alignat*}
$$

#### Step 2: Compute Dot Products
Next, we calculate the inner products between our target words and the reference word *information*:

$$
\begin{alignat*}{4}
&& \overrightarrow{\text{cherry}} \cdot \overrightarrow{\text{information}} &= (442 \times 5) + (8 \times 3982) + (2 \times 3325) && \\
&& &= 2210 + 31856 + 6650 && \\
&& &= 40716 && \\
\end{alignat*}
$$

$$
\begin{alignat*}{4}
&& \overrightarrow{\text{digital}} \cdot \overrightarrow{\text{information}} &= (5 \times 5) + (1683 \times 3982) + (1670 \times 3325) && \\
&& &= 25 + 6701706 + 5552750 && \\
&& &= 12254481 && \\
\end{alignat*}
$$

#### Step 3: Compute Cosine Similarities
Finally, we divide the dot products by the products of the lengths:

$$\begin{alignat*}{4}
&& \text{cosine}(\overrightarrow{\text{cherry}}, \overrightarrow{\text{information}}) &= \dfrac{40716}{442.077 \times 5187.675} && \\
&& &= \dfrac{40716}{2293351.488} && \\
&& &\approx 0.01775 \approx 0.018 && \\
\end{alignat*}
$$

$$
\begin{alignat*}{4}
&& \text{cosine}(\overrightarrow{\text{digital}}, \overrightarrow{\text{information}}) &= \dfrac{12254481}{2370.952 \times 5187.675} && \\
&& &= \dfrac{12254481}{12299729.076} && \\
&& &\approx 0.99632 \approx 0.996 && \\
\end{alignat*}
$$

The model correctly determines that *information* is extremely close to *digital* ($\approx 0.996$) but practically unrelated to *cherry* ($\approx 0.018$), which aligns perfectly with human language intuition.

### 2.2.6. Geometric Angle vs. Cosine Value
To build a physical intuition of this math, visualize the vectors as arrows emanating from the origin:
* When two vectors are highly similar, they point in nearly the same direction. The physical **angle** $\theta$ between them is very small (near $0^\circ$). Since $\cos(0^\circ) = 1$, a smaller angle yields a **larger cosine similarity value**.
* When two vectors have completely distinct word-context patterns, they point in perpendicular directions. The angle between them is $90^\circ$. Since $\cos(90^\circ) = 0$, orthogonal vectors yield a **cosine similarity of $0$**.

## 2.3. Term Weighting and TF-IDF Transformation

### 2.3.1. Term Frequency (TF): Logarithmic Squashing
While cosine similarity solves the length bias, raw word counts still introduce a major problem: **high-frequency words**.
A word appearing 100 times in a document does not make that document 100 times more relevant to the term. A play containing 14 occurrences of *battle* is not twice as likely to be a military history play as a play containing 7 occurrences.

To solve this, we apply a logarithmic "squashing" function to raw term frequencies. If $\text{count}(t,d)$ is the raw frequency of term $t$ in document $d$, we define the log-weighted term frequency $\text{tf}_{t,d}$ as:

$$ \text{tf}_{t,d} = \begin{cases}
                        1 + \log_{10} \text{count}(t,d) & \text{if count}(t,d) > 0 \\
                        \\
                        0 & \text{otherwise} 
                      \end{cases}
$$

Under this logarithmic mapping:
* $\text{count} = 0 \implies \text{tf} = 0$
* $\text{count} = 1 \implies \text{tf} = 1 + \log_{10}(1) = 1 + 0 = 1$
* $\text{count} = 10 \implies \text{tf} = 1 + \log_{10}(10) = 1 + 1 = 2$
* $\text{count} = 100 \implies \text{tf} = 1 + \log_{10}(100) = 1 + 2 = 3$
* $\text{count} = 1000 \implies \text{tf} = 1 + 2 = 4$

This logarithmic squashing prevents high-frequency terms from dominating the similarity score.

### 2.3.2. Document Frequency (DF) and Inverse Document Frequency (IDF)
Term frequency is a local document-level count. However, we also need a global weight to discount words that occur frequently across the *entire collection* (such as *good*, *sweet*, *the*, or *and*) because they have no discriminative power.

The **document frequency** $\text{df}_t$ of a term $t$ is defined as the number of documents in the collection in which term $t$ appears.

To penalize ubiquitous terms, we compute the **Inverse Document Frequency (IDF)** weight:

$$ \text{idf}_t = \log_{10} \dfrac{N}{\text{df}_t} $$

Where:
* $N$ is the total number of documents in the collection.
* $\text{df}_t$ is the number of documents containing term $t$.

#### Mathematical Intuition of IDF:
* If a word occurs in every single document in the collection ($\text{df}\_t = N$), the ratio becomes $\dfrac{N}{N} = 1$. Since $\log_{10}(1) = 0$, the word receives an IDF weight of exactly $0$. This beautifully zeroes out completely non-discriminative words like *good* or *sweet*.
* If a word occurs in only a single document ($\text{df}\_t = 1$), it represents a highly specific signature word. The ratio becomes $\dfrac{N}{1} = N$, yielding a maximum IDF weight of $\log_{10} N$.

Consider these actual IDF values from Shakespeare's corpus of $N = 37$ plays:

| Word | Document Frequency ($\text{df}$) | IDF Score ( $\log\_{10}(\dfrac{37}{\text{df}})$ ) |
| :--- | :---: | :---: |
| **Romeo** | 1 | $\log_{10}(37/1) \approx 1.57$ |
| **salad** | 2 | $\log_{10}(37/2) \approx 1.27$ |
| **Falstaff** | 4 | $\log_{10}(37/4) \approx 0.967$ |
| **forest** | 12 | $\log_{10}(37/12) \approx 0.489$ |
| **battle** | 21 | $\log_{10}(37/21) \approx 0.246$ |
| **wit** | 34 | $\log_{10}(37/34) \approx 0.037$ |
| **fool** | 36 | $\log_{10}(37/36) \approx 0.012$ |
| **good** | 37 | $\log_{10}(37/37) = 0$ |
| **sweet** | 37 | $\log_{10}(37/37) = 0$ |

### 2.3.3. The Complete TF-IDF Weighting Formula and Matrix Transformation
By combining local term frequency (TF) and global inverse document frequency (IDF), we obtain the complete **TF-IDF weight** for a term $t$ in document $d$:

$$ \text{tf-idf}(t,d) = \text{tf}_{t,d} \times \text{idf}_t $$

To transform a raw term-document matrix into a TF-IDF weighted matrix, we replace every raw coordinate cell with its corresponding TF-IDF weight.

#### Detailed Weighting Calculation Example:
Let's compute the TF-IDF weight for the word *battle* in the play *Julius Caesar* using Shakespeare's corpus:
* The raw count of *battle* in *Julius Caesar* is $7$ (from our raw counts table).
* The total corpus contains $N = 37$ plays, and *battle* appears in $\text{df} = 21$ of them.

We perform the algebraic calculation step-by-step:

$$\begin{alignat*}{4}
&& \text{tf}_{\text{battle}, \text{Julius Caesar}} &= 1 + \log_{10}(7) && \text{Logarithmic TF formulation} \\
&& &\approx 1 + 0.8451 && \\
&& &\approx 1.8451 && \\
\end{alignat*}$$

$$\begin{alignat*}{4}
&& \text{idf}_{\text{battle}} &= \log_{10} \left( \dfrac{37}{21} \right) && \text{Inverse Document Frequency formulation} \\
&& &\approx \log_{10}(1.7619) && \\
&& &\approx 0.2460 && \\
\end{alignat*}$$

$$\begin{alignat*}{4}
&& \text{tf-idf}(\text{battle}, \text{Julius Caesar}) &= \text{tf}_{\text{battle}, \text{Julius Caesar}} \times \text{idf}_{\text{battle}} && \text{Compute the product} \\
&& &\approx 1.8451 \times 0.2460 && \\
&& &\approx 0.4539 && \\
\end{alignat*}$$

| Term | As You Like It | Twelfth Night | Julius Caesar | Henry V |
| :--- | :---: | :---: | :---: | :---: |
| **battle** | 0.2460 | 0.0000 | 0.4539 | 0.5200 |
| **good** | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **fool** | 0.0307 | 0.0332 | 0.0120 | 0.0192 |
| **wit** | 0.0851 | 0.0805 | 0.0481 | 0.0547 |


Applying this transformation across the entire matrix changes the coordinates significantly:
* Words like *good* receive an IDF of $0$, completely zeroing out their coordinates across all plays. This mathematically eliminates their ability to artificially inflate document similarities.
* The histories become closer: the cosine similarity between *Henry V* and *Julius Caesar* rises to $0.99$.
* The high-frequency noise is successfully suppressed, allowing more meaningful lexical patterns to emerge.

# 3: Sparse Vector Representations - Pointwise Mutual Information

Pointwise Mutual Information (PMI) is a mathematically rigorous alternative to Term Frequency-Inverse Document Frequency (TF-IDF) for sparse vector representations. While TF-IDF serves as an excellent information retrieval weighting scheme, it primarily measures term specificity relative to documents. Pointwise Mutual Information, however, leverages probability theory to distinguish meaningful linguistic associations from random chance co-occurrences. This section outlines the probability structures of PMI, its positive-bounded variant (PPMI), and compares their empirical effects on vector space modeling.

## 3.1. Probability and Co-occurrence in Vector Spaces

### 3.1.1. Coincidence vs. Statistical Relationship
In large collections of text, many words appear together purely by chance. The core motivation behind Pointwise Mutual Information is to ask: *"When we observe two linguistic events happening together, is there an interesting semantic connection, or is it a mere statistical coincidence?"*
* **Under Independence:** If two words $w$ and $d$ are completely unrelated, their joint probability of co-occurring in the same context is simply the product of their individual base rates:

$$ P(w, d) = P(w)P(d) $$

* **Under Association:** If there is a strong semantic relationship, the joint probability will be significantly higher than if they were independent:

$$ P(w, d) > P(w)P(d) $$

* **Under Disassociation (Negative Interaction):** If two words repel each other (e.g., they belong to different domains or registers), the joint probability will be lower than the independent expectation:

$$ P(w, d) < P(w)P(d) $$

### 3.1.2. Unigram Likelihood of Words and Documents
To operationalize this probabilistically on a term-document matrix, we represent words and documents as events in a joint probability space. Let $N$ represent the total count of all word tokens across the entire corpus (the sum of all entries in the co-occurrence matrix).
We estimate the probabilities using **Maximum Likelihood Estimates (MLE)** directly from the corpus counts:

1. **Unigram Word Probability $P(w)$:** The marginal probability of encountering word $w$ at any random position in the corpus.

    $$P(w) = \dfrac{\text{count}(w)}{N}$$
 
    where $\text{count}(w)$ is the sum of counts for word $w$ across its row in the matrix.
 
2. **Unigram Document Probability $P(d)$:** The marginal probability of a random word token landing inside document $d$. This is equivalent to concatenating all documents and calculating the probability that a randomly selected position falls within the boundaries of document $d$.

    $$P(d) = \dfrac{\text{count}(d)}{N}$$

    where $\text{count}(d)$ is the total word count of document $d$ (the sum of its column in the matrix).

3. **Joint Probability $P(w, d)$:** The probability of observing word $w$ in document $d$.

    $$P(w, d) = \dfrac{\text{count}(w, d)}{N}$$

    where $\text{count}(w, d)$ is the raw frequency of word $w$ inside document $d$.

## 3.2. Pointwise Mutual Information (PMI)

### 3.2.1. Definition and Mathematical Formulation
Pointwise Mutual Information (PMI) is defined as the log-transformed ratio of the joint probability of two events to their expected probability under the assumption of independence:

$$ PMI(w, d) = \log_2 \dfrac{P(w, d)}{P(w)P(d)} $$

For computational linguistics, we evaluate this ratio using our unigram MLEs. Since we are using $\log_2$, the resulting value is measured in **bits of information**. We can derive the explicit relationship between raw corpus counts and the PMI value as follows:

$$\begin{alignat*}{4}
&& PMI(w, d) &= \log_2 \dfrac{P(w, d)}{P(w)P(d)} && \text{Definition of PMI} \\
&& &= \log_2 \dfrac{\left( \dfrac{\text{count}(w, d)}{N} \right)}{\left( \dfrac{\text{count}(w)}{N} \right) \left( \dfrac{\text{count}(d)}{N} \right)} && \text{Substitute MLE probability formulas} \\
&& &= \log_2 \left( \dfrac{\text{count}(w, d)}{N} \times \dfrac{N^2}{\text{count}(w) \times \text{count}(d)} \right) && \text{Multiply by the reciprocal of the denominator} \\
&& &= \log_2 \dfrac{\text{count}(w, d) \times N}{\text{count}(w) \times \text{count}(d)} && \text{Simplify the scalar fraction } N \\
\end{alignat*}$$

### 3.2.2. Joint Probability vs. Independent Expectation
To gain math intuition for this formula, we can rewrite the denominator to express the **expected count** of word $w$ inside document $d$:

$$ \text{Expected Count}(w, d) = P(w) \times \text{count}(d) = \dfrac{\text{count}(w) \times \text{count}(d)}{N} $$

Thus, the ratio simplifies to the ratio of observed occurrence to independent expected occurrence:

$$ PMI(w, d) = \log_2 \dfrac{\text{Observed Count}(w, d)}{\text{Expected Count}(w, d)} $$

This formulation allows us to interpret the resulting PMI scale intuitively:
* **$PMI(w, d) = 0$:** The observed count matches the expected count exactly ($Ratio = 1$). The occurrence of word $w$ in document $d$ is purely due to chance.
* **$PMI(w, d) > 0$:** The observed count is greater than expected. The word occurs in the document significantly more than expected, suggesting a meaningful topical or semantic relationship.
* **$PMI(w, d) < 0$:** The observed count is less than expected. This indicates a negative correlation, meaning document $d$'s topic actively repels the usage of word $w$.

#### Mathematical Walkthrough: *fool* in *Twelfth Night*
Let us evaluate a concrete calculation of PMI using a Shakespearean term-document matrix. Suppose we are given the following global values for a small corpus:
* Total tokens in corpus $N = 496$
* Total count for the word *fool* across all plays $\text{count}(\text{fool})= 93$
* Size of the play *Twelfth Night* $\text{count}(\text{Twelfth Night}) = 148$
* Observed count of *fool* in *Twelfth Night* $\text{count}(\text{fool}, \text{Twelfth Night}) = 55$

We calculate the expected count of *fool* in *Twelfth Night* under independence:

$$\begin{alignat*}{4}
&& \text{Expected Count}(\text{fool}, \text{Twelfth Night}) &= \dfrac{\text{count}(\text{fool}) \times \text{count}(\text{Twelfth Night})}{N} && \text{Apply Expected Count formula} \\
&& &= \dfrac{93 \times 148}{496} && \text{Substitute given values} \\
&& &= \dfrac{13764}{496} && \\
&& &= 27.75 && \text{Expected occurrences under independence} \\
\end{alignat*}$$

Now, we calculate the PMI of *fool* in *Twelfth Night* using $\log_2$:

$$\begin{alignat*}{4}
&& PMI(\text{fool}, \text{Twelfth Night}) &= \log_2 \dfrac{\text{Observed Count}(\text{fool}, \text{Twelfth Night})}{\text{Expected Count}(\text{fool}, \text{Twelfth Night})} && \text{Apply PMI observed/expected ratio} \\
&& &= \log_2 \dfrac{55}{27.75} && \text{Substitute values} \\
&& &\approx \log_2(1.98198) && \\
&& &\approx 0.9870 && \text{Evaluate log base 2} \\
\end{alignat*}$$

**Linguistic Intuition:** A PMI of approximately $0.987$ bits of information indicates that the word *fool* occurs roughly $1.98$ times (almost twice) as often in *Twelfth Night* as we would expect by random chance. This suggests a strong semantic association between the play's comedic themes and the term.

## 3.3. Positive Pointwise Mutual Information (PPMI)

### 3.3.1. The Issue of Negative PMI Values in Small Samples
While the standard PMI formula covers both positive and negative relationships, the negative values are highly problematic in practice. This stems from **sampling bias** and the unreliability of low-frequency non-occurrences in small document samples:
1. It is extremely difficult to reason about events that do not happen when deal with small document samples and small base rate probabilities.
2. If a word like *battle* appears $0$ times in *Twelfth Night*, we obtain an observed count of $0$, which yields:

$$ P(\text{battle}, \text{Twelfth Night}) = 0 \implies PMI(\text{battle}, \text{Twelfth Night}) = \log_2(0) = -\infty $$

3. This is a massive distortion: a single missing word in a small document does not imply a negative relationship of infinite magnitude; it is simply an artifact of a limited sample.
4. Even for non-zero negative PMI values, the numbers are highly unstable and do not provide a robust signal for vector spaces.

### 3.3.2. The PPMI Thresholding Operation
To solve this sampling instability, NLP practitioners employ **Positive Pointwise Mutual Information (PPMI)**. PPMI replaces all negative and infinite negative PMI values with $0$, keeping only the positive associations where words occur more frequently than expected by chance:

$$ PPMI(w, d) = \max(PMI(w, d), 0) $$

This simple thresholding function acts as an elegant mathematical filter, retaining only positive semantic evidence and suppressing the noisy, highly unreliable negative signals.

### 3.3.3. Comparative Analysis: PPMI vs. TF-IDF on Shakespeare's Plays
The choice of vector transformations significantly influences the spatial layout and neighborhood relationships within the vector space. Below is an empirical comparison of how raw counts, TF-IDF, and PPMI affect the cosine similarities between Shakespearean comedies and histories.

#### Raw Word Counts: The Frequency Bias Problem
* **Mechanics:** Vectors are constructed directly from raw word counts.
* **Spatial Distortion:** Frequent filler words like *good* appear in huge numbers across all plays, dragging all vectors toward a central axis.
* **Outcome:** Comedies like *As You Like It* exhibit unnaturally high similarities to histories like *Julius Caesar* due to shared, non-discriminative high-frequency terms. The cosine similarities are inflated by incidental overlap.

#### TF-IDF: The Document-Frequency Discount
* **Mechanics:** High-frequency, ubiquitous terms are heavily penalized using Inverse Document Frequency ($IDF$).
* **Spatial Distortion:** Terms like *good* receive an $IDF$ of $0$, completely eliminating their coordinates.
* **Outcome:** The histories are brought closer together (the similarity between *Henry V* and *Julius Caesar* rises to $0.99$), and comedies are separated from histories. However, some anomalies remain: *As You Like It* is still artificially close to the histories because of occasional occurrences of military terms (*battle*, *soldier*), which receive significant weight.

#### PPMI: Statistical Over-Expectation Filtering
* **Mechanics:** All counts are evaluated against their expected probability under independence. Negative PMI scores are thresholded to $0$.
* **Spatial Distortion:** Because the occasional mentions of *battle* and *soldier* in *As You Like It* are actually *less* than what would be expected by random chance (given the base rate of those words), they are assigned negative PMI scores, which PPMI immediately zeroes out.  PPMI table of our Shakespeare's play is: 

| Term | As You Like It | Twelfth Night | Julius Caesar | Henry V |
| :--- | :---: | :---: | :---: | :---: |
| **battle** | 0.0000 | 0.0000 | 1.1200 | 1.4500 |
| **soldier** | 0.0000 | 0.0000 | 1.0500 | 1.3500 |
| **good** | 0.0000 | 0.0000 | 0.2800 | 0.2100 |
| **fool** | 0.1100 | 0.9870 | 0.0000 | 0.0000 |
| **wit** | 0.5200 | 0.2900 | 0.0000 | 0.0000 |

* **Outcome:** PPMI achieves **complete separation** between comedies and histories.  PPMI table of our Shakespeare's play is: 
  * *Julius Caesar* and *Henry V* become mutual nearest neighbors.
  * *As You Like It* and *Twelfth Night* become mutual nearest neighbors.
  * The oddly high cosine similarity between *As You Like It* and the histories is completely eliminated, demonstrating PPMI's superior ability to filter out chance co-occurrences and isolate true semantic signatures.



# 4: Dense Vector Representations - Latent Semantic Analysis (LSA)

Latent Semantic Analysis (LSA)—historically known as Latent Semantic Indexing (LSI) in information retrieval 211]—is a powerful unsupervised technique that addresses the fundamental limitations of sparse, count-based vector space models. While models like TF-IDF and PPMI successfully weight term importance, they are fundamentally constrained by the **vocabulary problem**: they represent language in a high-dimensional space where words are treated as independent, orthogonal dimensions. Consequently, these models fail to capture deep semantic connections between different words that share meaning (synonymy) or to resolve words that have multiple meanings depending on context (homonymy). LSA solves these problems by applying Singular Value Decomposition (SVD) to a term-document matrix, projecting the sparse high-dimensional representation into a low-dimensional, dense latent semantic space.

## 4.1. Linear Algebra Foundations of Matrix Decomposition

### 4.1.1. Singular Value Decomposition (SVD): Mathematical Representation
Singular Value Decomposition (SVD) is a fundamental theorem of linear algebra which states that any real rectangular matrix $X$ of size $M \times N$ (such as our term-document matrix with $M$ terms and $N$ documents) can be factored into a product of three constituent matrices:

$$X = U S V^T$$

Where the dimensions and properties of these matrices are defined as follows:
*   **$X$ ($M \times N$):** The original term-document matrix.
*   **$U$ ($M \times R$):** A matrix whose columns are the **left singular vectors** of $X$. These vectors represent orthonormal coordinates for the terms in the vocabulary.
*   **$S$ ($R \times R$):** A diagonal matrix containing the **singular values** of $X$. The diagonal entries are non-negative, real numbers sorted in descending order of magnitude:

    $$s_1 \ge s_2 \ge \dots \ge s_R \ge 0$$

    These singular values represent the strength or "importance" of each latent dimension in accounting for the variance in the data.
*   **$V$ ($N \times R$):** A matrix whose columns are the **right singular vectors** of $X$. Its transpose $V^T$ has dimensions $R \times N$. These vectors represent orthonormal coordinates for the documents in the corpus.
*   **$R$ (Rank):** The mathematical rank of $X$, which represents the number of linearly independent rows or columns in the matrix. The rank $R$ is guaranteed to be less than or equal to the minimum of $M$ and $N$ ($R \le \min(M, N)$ ).

This decomposition is mathematically exact, meaning that multiplying $U$, $S$, and $V^T$ together will perfectly reconstruct the original term-document matrix $X$:

$$\begin{alignat*}{4}
&& X &= U S V^T && \text{Exact decomposition of } X \\
\end{alignat*}$$

### 4.1.2. Left Singular Vectors, Right Singular Vectors, and Singular Values
To build math intuition for this factorization, we can think of SVD as decomposing a complex, high-dimensional space into three distinct, simpler geometric transformations:
1.  **Left Singular Vectors ($U$):** The columns of $U$ represent the principal axes of the term space. Each of the $M$ terms is represented as a coordinate vector along $R$ orthogonal latent dimensions. Because these vectors are orthonormal, their dot product with each other is $1$ if they are the same vector, and $0$ if they are different (i.e., $U^T U = I$, where $I$ is the identity matrix).
2.  **Singular Values ($S$):** The diagonal matrix $S$ acts as a scaling factor. Each singular value $s_i$ corresponds to the amount of variance or "semantic energy" captured by its respective latent dimension. Because they are sorted in descending order, the first few dimensions capture the vast majority of the thematic structure of the corpus, while the later dimensions represent minor variations, grammatical patterns, or random noise.
3.  **Right Singular Vectors ($V$):** The columns of $V$ (or rows of $V^T$) represent the principal axes of the document space. Each of the $N$ documents is mapped to a coordinate vector along the same $R$ orthogonal latent dimensions, satisfying $V^T V = I$.

## 4.2. Truncated SVD and Dimensionality Reduction

### 4.2.1. The Truncated SVD Approximation
While exact SVD is mathematically elegant, reconstructing $X$ perfectly is not useful because $X$ is filled with sparse, noisy, and redundant co-occurrence counts. LSA's real power comes from **Truncated SVD**, which forces a dramatic dimensionality reduction by keeping only the top $K$ singular values and discarding the rest:

$$X \approx U_K S_K V_K^T$$

Where we select a hyperparameter $K$ such that $K \ll R$ (typically $K$ is in the range of $300$ to $500$ for large corpora). We construct the truncated matrices as follows:
*   **$U_K$ ($M \times K$):** The first $K$ columns of $U$, representing terms in a $K$-dimensional latent space.
*   **$S_K$ ($K \times K$):** The top $K \times K$ diagonal submatrix of $S$, containing only the $K$ largest singular values.
*   **$V_K^T$ ($K \times N$):** The first $K$ rows of $V^T$ (or first $K$ columns of $V$), representing documents in the $K$-dimensional latent space.

According to the **Eckart-Young-Mirsky Theorem**, this truncated matrix product $U_K S_K V_K^T$ represents the mathematically optimal rank-$K$ approximation to the original matrix $X$ under both the Frobenius norm and the spectral norm. In other words, it is the best possible least-squares reconstruction of the original term-document matrix using only $K$ latent dimensions.

### 4.2.2. Inducing Latent Word and Document Embeddings
Instead of multiplying these truncated matrices back together to reconstruct an approximation of $X$, LSA directly uses the reduced-dimensional matrices to define **dense embeddings** for words and documents in the latent space:

1.  **Dense Word (Term) Embeddings ($W$):**
    We construct the word embedding matrix $W$ of size $M \times K$ by multiplying the truncated left singular matrix $U_K$ (which the lecture refers to as $T$) by the singular value matrix $S_K$:

    $$W = T S_K$$

    This operation effectively scales each latent coordinate of a term by the strength (singular value) of that latent dimension. Each row vector $\overrightarrow{w}_i$ in $W$ represents a dense, continuous $K$-dimensional embedding of word $i$:

    $$\overrightarrow{w}_i = \overrightarrow{t}_i S_K$$

    > **✏️ Note on Vector-Matrix Multiplication:** Mathematically, $\overrightarrow{t}\_i$ is a $1 \times K$ row vector and $S_K$ is a $K \times K$ diagonal matrix. This operation is a standard **row vector-to-matrix multiplication** (denoted by juxtaposition), NOT a dot product (which is only defined between two vectors of the same dimension and results in a scalar). Because $S_K$ is a diagonal matrix, this multiplication simply scales each element of the coordinate vector $\overrightarrow{t}\_i$ by the corresponding singular value $s_k$:
    >$$\overrightarrow{w}\_i = [t_{i,1} \cdot s_1, \, t_{i,2} \cdot s_2, \, \dots, \, t_{i,K} \cdot s_K]$$

2.  **Dense Document Embeddings ($D_{\text{dense}}$):**
    Similarly, we construct the document embedding matrix $D_{\text{dense}}$ of size $N \times K$ by multiplying the truncated right singular matrix $V_K$ (which the lecture refers to as $D$) by the singular value matrix $S_K$:

    $$D_{\text{dense}} = D S_K$$

    Each row vector $\overrightarrow{d}\_j$ in $D_{\text{dense}}$ represents a dense, continuous $K$-dimensional embedding of document $j$:

    $$\overrightarrow{d}\_j = \overrightarrow{v}_j S_K$$

    Just like with the word vectors, this represents a **row vector-to-matrix multiplication** where each coordinate of the document's singular vector $\overrightarrow{v}\_j$ is scaled by the corresponding singular value $s_k$:

    $$\overrightarrow{d}\_j = [v_{j,1} \cdot s_1, \, v_{j,2} \cdot s_2, \, \dots, \, v_{j,K} \cdot s_K]$$

By operating directly within these low-dimensional spaces, we can compute similarities between terms or between documents using cosine similarity, completely bypassing the need to ever reconstruct the large $M \times N$ sparse approximation.

### 4.2.3. Empirical Search for Hyperparameter K
While linear algebra guarantees that a given $K$ provides the best rank- $K$ approximation, it cannot tell us what the optimal value of $K$ is for capturing natural language semantics. Choosing $K$ represents a fundamental trade-off:
*   **If $K$ is too small (e.g., $K < 100$):** The latent space is over-compressed. The singular values are truncated too early, discarding vital semantic structure and leaving the model underfitted.
*   **If $K$ is too large (e.g., $K \to R$):** The model begins to capture minor grammatical quirks, corpus-specific noise, and accidental co-occurrences. The representation reverts to the sparse, noisy behavior of TF-IDF, losing its inductive smoothing properties.

**Empirical Range:** Historically, for standard English corpora with vocabularies and document collections of around $50,000$ items, setting $K$ to the range of **$300$ to $500$** has yielded optimal performance on downstream semantic tasks. Because there is no analytical formula to calculate the ideal $K$, NLP practitioners must run an empirical hyperparameter search, evaluating different values of $K$ on a validation set for a specific downstream task.

## 4.3. Solving the Vocabulary Problem

### 4.3.1. Higher-Order Co-occurrence
The **vocabulary problem** arises because natural language allows humans to express the same underlying concept using completely different words. Two synonymous terms like *bison* and *buffalo* might never appear together in the same document because they are in complementary distribution:
*   *Document 1:* "The majestic **bison** roamed across the grassy plains."
*   *Document 2:* "A massive herd of **buffalo** grazed near the river."

Under any sparse count-based model (like TF-IDF or PPMI), the coordinate dimension for *bison* in Document 1 is positive, while its dimension for *buffalo* is $0$. Conversely, in Document 2, *buffalo* is positive and *bison* is $0$. Because these terms share no overlapping active dimensions, their cosine similarity is exactly $0$—they are mathematically orthogonal, indicating no relation whatsoever.

LSA elegantly solves this through **higher-order co-occurrence**. Even if *bison* and *buffalo* never co-occur, they co-occur with the **same set of words** (e.g., *graze*, *herd*, *plains*, *grass*, *majestic*):
*   **First-order co-occurrence:** Direct co-occurrence between two words in a context window (e.g., *bison* and *grass*).
*   **Second-order co-occurrence:** Two words sharing similar neighbors (e.g., *bison* and *buffalo* both co-occur with *grass*).
*   **Higher-order co-occurrence:** Deep, transitive chains of contextual similarity captured across the entire corpus by the SVD decomposition.

Because SVD decomposes the global co-occurrence structure of the entire matrix simultaneously, it recognizes that *bison* and *buffalo* share an identical pattern of contextual neighborhoods. When we truncate the space to $K$ latent dimensions, these synonymous words are projected onto nearby (or even identical) coordinates.

#### The School Mascot Toy Example
To see LSA's inductive smoothing in action, consider the $6 \times 7$ term-document matrix shown below, representing four school mascots (*buffalo*, *bison*, *slug*, *anteater*) and two subjective adjectives (*cool*, *pathetic*):

| Term | D1 | D2 | D3 | D4 | D5 | D6 | D7 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **buffalo** | 1 | 0 | 1 | 0 | 0 | 0 | 0 |
| **bison** | 0 | 1 | 0 | 1 | 0 | 0 | 0 |
| **cool** | 1 | 1 | 1 | 1 | 1 | 0 | 0 |
| **slug** | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| **anteater** | 0 | 0 | 0 | 0 | 0 | 0 | 1 |
| **pathetic** | 0 | 0 | 0 | 0 | 0 | 1 | 1 |

**Analysis of the Raw Counts Matrix:**
*   *buffalo* and *bison* have zero overlapping documents. Their dot product is $0$, yielding a cosine similarity of exactly $0.0$.
*   *slug* and *anteater* also have zero overlapping documents. Their cosine similarity is $0.0$.
*   Every document that contains *buffalo* or *bison* also contains the word *cool*.
*   Every document that contains *slug* or *anteater* also contains the word *pathetic*.

When we apply a truncated SVD with $K = 2$ and construct the word embedding matrix $W = T S_K$ to project this $7$-dimensional space down to $2$ dimensions, the resulting cosine similarities transform dramatically:
*   $\text{cosine}(\overrightarrow{\text{buffalo}}, \overrightarrow{\text{bison}}) \to 1.0$
*   $\text{cosine}(\overrightarrow{\text{slug}}, \overrightarrow{\text{anteater}}) \to 0.91$
*   $\text{cosine}(\overrightarrow{\text{buffalo}}, \overrightarrow{\text{cool}}) \to 0.98$
*   $\text{cosine}(\overrightarrow{\text{slug}}, \overrightarrow{\text{pathetic}}) \to \text{high positive association}$
*   $\text{cosine}(\overrightarrow{\text{buffalo}}, \overrightarrow{\text{pathetic}}) \to \text{negative association}$

**Linguistic Explanation:** SVD successfully abstracts away from the superficial lexical surface strings. It induces that because *buffalo* and *bison* have an identical pattern of co-occurring with *cool* and never co-occurring with *pathetic*, *slug*, or *anteater*, they are semantically identical in the latent context of this corpus.

### 4.3.2. Resolving Synonymy and Homonymy
By representing words in a dense, continuous latent space, LSA addresses both major axes of vocabulary ambiguity:
1.  **Synonymy (Many words, one meaning):** As shown above, SVD collapses different synonymous strings onto similar latent dimensions because they share common context words.
2.  **Homonymy/Polysemy (One word, many meanings):** In a count-based model, a polysemous word like *bank* has a single, static vector that is an average of its financial and river bank counts, which muddies the signal. LSA projects this word onto latent dimensions that represent distinct topical clusters. While a static embedding model still yields a single vector per word, the latent coordinates represent a weighted combination of its underlying senses, allowing downstream classifiers to leverage contextual clues to disambiguate meaning.

## 4.4. Information Retrieval with LSA (Latent Semantic Indexing)

In traditional Information Retrieval (IR), matching a user query to documents using raw terms fails when the user searches for "bison" but a highly relevant document only contains the word "buffalo". Latent Semantic Indexing (LSI) solves this by performing the search entirely within the low-dimensional, dense latent space.

### 4.4.1. Representing Queries as Pseudo-Documents
To match a user's short search query against our dense document embeddings, we must first represent the query in the same $K$ -dimensional coordinate system. We treat the query as a very short text document, known as a **pseudo-document** .


We project the query into the **unscaled document space $D$** (which is the truncated right singular vector matrix $V_K$). This is because the documents in our database are represented as rows in $D$, and to perform a valid cosine similarity comparison, the query and the documents must reside in the exact same geometric coordinate system.

#### Mathematical Proof of the Document Projection Matrix $T S_K^{-1}$
To discover the exact transformation required to project any raw word frequency vector into the document space $D$, we can derive it directly from the fundamental truncated SVD equation:

$$X \approx T S_K D^T$$

Where:
*   $X$ is the sparse $M \times N$ term-document co-occurrence matrix.
*   $T$ (the left singular matrix $U_K$) is an orthonormal $M \times K$ matrix representing terms in the latent space, which satisfies $T^T T = I_K$ (where $I_K$ is the $K \times K$ identity matrix).
*   $S_K$ is the diagonal $K \times K$ singular value matrix.
*   $D^T$ (the transposed right singular matrix $V_K^T$) is an orthonormal $K \times N$ matrix representing documents in the latent space, satisfying $D^T D = I_K$.

We can mathematically isolate $D^T$ by performing a sequence of left-multiplications [51]:

$$\begin{alignat*}{4}
&& X &\approx T S_K D^T && \text{Truncated SVD approximation formula} \\
&& T^T X &\approx T^T T S_K D^T \quad && \text{Left-multiply both sides by the transpose } T^T \\
&& T^T X &\approx I_K S_K D^T && \because T^T T = I_K \text{ (since columns of } T \text{ are orthonormal)} \\
&& T^T X &\approx S_K D^T && \text{Simplify the identity matrix multiplication} \\
&& S_K^{-1} T^T X &\approx D^T && \text{Left-multiply both sides by the inverse } S_K^{-1}
\end{alignat*}$$

Now, we take the transpose of both sides to isolate the document matrix $D$ of size $N \times K$:

$$\begin{alignat*}{4}
&& D &= (D^T)^T && \text{Property of double transposition} \\
&& &\approx (S_K^{-1} T^T X)^T \quad && \text{Substitute our derived expression for } D^T \\
&& &\approx X^T (T^T)^T (S_K^{-1})^T \quad && \text{Apply the transpose product rule: } (ABC)^T = C^T B^T A^T \\
&& &\approx X^T T (S_K^{-1})^T && \because (T^T)^T = T \\
&& &\approx X^T T S_K^{-1} && \because (S_K^{-1})^T = S_K^{-1} \text{ (since diagonal matrices are symmetric)}
\end{alignat*}$$

This mathematical proof yields our key transformation formula:
$$D \approx X^T T S_K^{-1}$$

This proves that any individual document vector $\overrightarrow{d}_j$ (a row of $D$ of size $1 \times K$) is constructed by taking its raw sparse term frequency vector $\overrightarrow{x}_j^T$ (a row of $X^T$ of size $1 \times M$) and right-multiplying it by the transformation matrix $T S_K^{-1}$:

$$\overrightarrow{d}_j = \overrightarrow{x}_j^T T S_K^{-1}$$

#### Projecting the Query Vector from $(1 \times M)$ space into $D$ $(1 \times K)$ space
Because our search query is a new pseudo-document, we must transform its raw sparse coordinates into the latent document space using the exact same projection operator. 

Let $\overrightarrow{q}$ represent our raw sparse query vector of size $M \times 1$ containing the counts or TF-IDF weights of the words present in the query. For example, if our query is *"cool slug"* and our vocabulary is $[\text{buffalo}, \text{bison}, \text{cool}, \text{slug}, \text{anteater}, \text{pathetic}]$, the raw vector is:

$$\overrightarrow{q} = [0, 0, 1, 1, 0, 0]^T$$

To project this query into the document space, we transpose it to a $1 \times M$ row vector $\overrightarrow{q}^T$ and right-multiply by our projection matrix:

$$\overrightarrow{q}_{\text{latent}} = \overrightarrow{q}^T T S_K^{-1}$$

Here, the projection is computed as a sequence of **vector-matrix multiplications** (juxtaposed without $\cdot$ to distinguish from dot products):
1.  **$\overrightarrow{q}^T T$ (Centroid Calculation):** We multiply the $1 \times M$ sparse vector $\overrightarrow{q}^T$ by the $M \times K$ term coordinate matrix $T$. This extracts the latent coordinates of the terms present in the query and sums them, representing the **centroid (average position)** of the query words in the latent space.

    $$(1 \times M) \times (M \times K) = (1 \times K)$$

2.  **Scaling by $S_K^{-1}$ (Normalizing Variance):** We right-multiply the centroid vector by the $K \times K$ inverse diagonal singular value matrix $S_K^{-1}$ (where the diagonal entries are $\dfrac{1}{s_k}$). This scales each latent dimension by its reciprocal singular value, ensuring that dominant, high-variance topics (represented by the largest singular values) do not completely overwhelm the subtle, highly specific thematic dimensions that are critical for precise document matching.

    $$(1 \times K) \times (K \times K) = (1 \times K)$$

The resulting projected query vector $\overrightarrow{q}_{\text{latent}}$ is a dense, continuous $1 \times K$ vector that resides in the exact same geometric space as the document vectors $\overrightarrow{d}_j$ in $D$, enabling a direct cosine similarity comparison.

### 4.4.2. Query Projection and Document Cosine Comparison
Once the query has been projected to its dense representation $\overrightarrow{q}_{\text{latent}}$ of size $1 \times K$, we can measure its similarity against every dense document vector $\overrightarrow{d}_j$ in our database [57, 58]:

$$\text{cosine}(\overrightarrow{q}_{\text{latent}}, \overrightarrow{d}_j) = \dfrac{\overrightarrow{q}_{\text{latent}} \cdot \overrightarrow{d}_j}{|\overrightarrow{q}_{\text{latent}}| |\overrightarrow{d}_j|}$$

We then sort the documents in descending order of their cosine similarity and return the top-matching documents to the user as the retrieval set.

#### Walkthrough of the *"cool slug"* Query
Using the toy mascot matrix, let us evaluate what happens when a user searches for *"cool slug"*:
1.  **The Raw Overlap Problem:** In our original raw corpus, there is **absolutely no document** that contains both of the words *cool* and *slug*. A traditional boolean search would fail to return any matches.
2.  **LSA Projection and Cosine Matching:** After projecting the query into our $2$-dimensional latent space, we compute the cosine similarity against all document embeddings.
3.  **The Winning Document:** The model evaluates **Document D5** as the absolute highest match, yielding an extremely high cosine similarity of **$0.999$**.

**How is this possible when D5 does not even contain the word *slug*?**
*   Document D5 contains the words *cool* and *anteater*.
*   In our $2$-dimensional latent space, *slug* and *anteater* have been mapped extremely close to each other, achieving a high term-term cosine similarity of **$0.91$**. SVD did this because they share an identical contextual pattern of co-occurring with *pathetic* [56].
*   Therefore, the model mathematically reasons that a document about a "cool anteater" (D5) is highly semantically relevant to a query searching for a "cool slug". 

This is the ultimate triumph of Latent Semantic Analysis: it transcends literal keyword matching to perform **semantic matching** based on the underlying conceptual structure of the language.
