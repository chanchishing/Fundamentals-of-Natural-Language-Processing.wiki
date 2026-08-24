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

