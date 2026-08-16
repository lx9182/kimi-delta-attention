# kimi delta attention (kda)

paper: "kimi linear: an expressive, efficient attention architecture" — kimi team (moonshot ai), arxiv:2510.26692

![kda architecture](KDA.png)

quick personal notes on how kda works, written to build intuition before diving into the full math. the notebook `kimi-delta-attention.ipynb` has the actual implementation + tests, this readme is just the "big picture" story.

---

## the idea, starting from softmax attention

standard softmax attention for a query at time $t$:

$$\mathbf{o}_t = \sum_{i \le t} \text{softmax}(\mathbf{q}_t^\top \mathbf{k}_i) \, \mathbf{v}_i = \sum_{i \le t} \frac{\exp(\mathbf{q}_t^\top \mathbf{k}_i)}{\sum_j \exp(\mathbf{q}_t^\top \mathbf{k}_j)} \, \mathbf{v}_i$$

the problem: to compute $\mathbf{o}_t$ you need every $\mathbf{k}_i, \mathbf{v}_i$ from the past — that's the kv cache, and it grows linearly with sequence length. this is what makes long-context inference expensive.

now, what if we drop the softmax (no more exponential, no normalization) and just keep the raw similarity score?

$$\mathbf{o}_t = \sum_{i \le t} (\mathbf{q}_t^\top \mathbf{k}_i) \, \mathbf{v}_i$$

since $\mathbf{q}_t^\top \mathbf{k}_i$ is just a scalar, we can move $\mathbf{q}_t$ outside the sum:

$$\mathbf{o}_t = \mathbf{q}_t^\top \left( \sum_{i \le t} \mathbf{k}_i \mathbf{v}_i^\top \right)$$

the part inside the parentheses is now a **fixed-size matrix** — call it $\mathbf{S}_t$:

$$\mathbf{S}_t = \sum_{i \le t} \mathbf{k}_i \mathbf{v}_i^\top = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t$$

$\mathbf{S}_t$ is a $d_k \times d_v$ matrix no matter how long the sequence gets — it doesn't grow with $t$. this is **linear attention**. instead of a kv cache that keeps every token, you keep one small "state" matrix that gets updated as you go, like an rnn hidden state.

---

## problem with linear attention

$\mathbf{S}_t$ just keeps accumulating $\mathbf{k}_t \mathbf{v}_t^\top$ forever — nothing ever gets removed. if the same key shows up twice with different values, they just pile on top of each other instead of the second one correcting the first. over a long sequence this causes interference and the model can't cleanly retrieve anything anymore.

## fix: the delta rule (deltanet)

instead of blindly adding $\mathbf{k}_t \mathbf{v}_t^\top$, first check what value is *currently* stored for this key, then only write the difference (the "delta"):

$$\mathbf{S}_t = \mathbf{S}_{t-1} + \beta_t\, \mathbf{k}_t \left(\mathbf{v}_t - \mathbf{S}_{t-1}^\top \mathbf{k}_t\right)^\top = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\, \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$$

$\beta_t$ is like a learning rate controlling how much of the correction to apply. this stops old and new writes under the same key from interfering with each other.

still a problem though: deltanet never forgets. every correction still lives in $\mathbf{S}$ forever, so very old, irrelevant info from way earlier in the sequence sticks around and clutters the memory.

## adding forgetting (gated deltanet)

add a decay term $\alpha_t \in [0,1]$ that shrinks the whole state a bit before writing the new correction:

$$\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\, \alpha_t\, \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$$

$\alpha_t$ is data-dependent (computed from the current token), so the model learns when to forget aggressively (new topic) vs. keep things around (still relevant context). but here $\alpha_t$ is a single scalar — every dimension of $\mathbf{S}$ decays at exactly the same rate.

## kda: fine-grained, per-channel forgetting

this is the actual contribution of the paper. instead of one scalar $\alpha_t$ for the whole state, use a **vector** $\boldsymbol{\alpha}_t \in [0,1]^{d_k}$ — one decay rate per channel/dimension:

$$\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\, \text{diag}(\boldsymbol{\alpha}_t)\, \mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$$

why this matters: different dimensions can now forget at different speeds. some channels can hold onto long-range info (slow decay), others track short-range/local stuff (fast decay). this is basically the same trick rope uses for positional info (different rotation frequency per dimension pair), except here it's a learnable decay instead of a fixed rotation. that's why the paper frames kda as acting like a *learnable positional encoding*.

---

## the parallel (chunkwise) form

everything above is written as a step-by-step recurrence — one token at a time, sequential, slow on gpu. training needs a parallel version.

honestly this part is the most complicated bit of the whole paper — see the notebook for the full derivation, the math gets pretty dense (wy representation, forward substitution, log-space cumulative decay, etc). but the core idea is simple:

- split the sequence into small chunks (say 64 tokens each)
- **intra-chunk**: within one chunk, tokens can attend to each other using regular (masked) matrix multiplication — fully parallel, no sequential loop needed
- **inter-chunk**: carry a single small state matrix $\mathbf{S}$ from one chunk to the next — this part has to stay sequential, but now it's only `sequence_length / chunk_size` steps instead of `sequence_length` steps

so instead of e.g. 4096 sequential steps, you get something like 64 chunks × (fast parallel work) + 64 sequential hand-offs. much friendlier for gpus.

**quick analogy:** think of a water tank. every day two things happen — some fraction of the water **evaporates** (this is the forget gate + delta erase, folded into one factor $a_t$), then someone **refills** a fixed amount (this is the new write, $b_t$):

$$\text{water}_t = a_t \times \text{water}_{t-1} + b_t$$

say we track 4 days, split into 2-day chunks:

| day | evaporation factor $a_t$ | refill $b_t$ |
|---|---|---|
| day 1 (chunk a) | 0.5 | 5 |
| day 2 (chunk a) | 0.5 | 10 |
| day 3 (chunk b) | 0.3 | 4 |
| day 4 (chunk b) | 0.3 | 8 |

checking the tank every day (sequential), starting empty: 
day1 = $0.5(0)+5=5$, 
day2 = $0.5(5)+10=12.5$, 
day3 = $0.3(12.5)+4=7.75$, 
day4 = $0.3(7.75)+8=10.325$.

now split into 2 crews, each covering one 2-day chunk:
- **in parallel**, each crew works out a formula for their own chunk — *"whatever the tank has at the start of my days, here's what it'll have at the end"* — without needing to know the tank's actual level yet:
  - chunk a's formula: end $= 0.5\times(0.5\times\text{start}+5)+10 = 0.25\times\text{start}+12.5$
  - chunk b's formula: end $= 0.3\times(0.3\times\text{start}+4)+8 = 0.09\times\text{start}+9.2$

  crew b can derive their formula at the exact same time as crew a — it only needs day 3 & 4's own evaporation/refill numbers, nothing from chunk a.

- **then sequentially**, plug the real numbers through, chunk by chunk: 
start = 0 
=> after chunk a: $0.25(0)+12.5=12.5$ (matches day 2) 
=> after chunk b: $0.09(12.5)+9.2=10.325$ (matches day 4, exactly).

same final answer as checking the tank every single day, but only 2 hand-offs instead of 4 — and the expensive part (deriving each chunk's formula) happens for every chunk at the same time. in the real kda algorithm the "water level" $\mathbf{S}$ is a matrix and the "evaporation factor" is a $(\mathbf{I}-\beta_t\mathbf{k}_t\mathbf{k}_t^\top)\text{diag}(\boldsymbol{\alpha}_t)$ matrix, so deriving each chunk's formula needs the wy/forward-substitution trick to stay efficient — but the parallel-then-chain structure is exactly this.

---

## putting it together (kda layer)

the full layer projects the input token into q/k/v, runs them through a short causal conv + swish, l2-normalizes q/k, computes the per-channel decay $\boldsymbol{\alpha}_t$ and learning rate $\beta_t$ from the token itself, runs the chunkwise kda recurrence, then applies an output gate + rmsnorm before the final projection. see `kimi-delta-attention.ipynb` for the full pytorch implementation, tests, and a step-by-step walkthrough of each piece above.

in the full kimi linear model, kda layers are interleaved with regular full-attention layers (3:1 ratio) — kda handles most of the sequence cheaply, and the occasional full-attention layer handles long-range retrieval that linear attention alone struggles with.
