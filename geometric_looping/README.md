# Idea

The idea is pretty simple. We know that language models are powerful and all. Recently, a bunch of labs are trying an approach that involves looping though layers given some prefill tokens. I will not say that I understand it fully. And maybe, that is why I started this. To not just figure out a way to do what we might say a form of dynamic looping, where we can, from the prefill prompt decide which layers to loop and how many times. 

I think the very first thing to do, is to do some thinking about how to do it and how others have approached it. 

One name that emerged on my radar while researching on people working on looped LMs is Sunny Sanyal. I found his blog-post [about looped GPT](https://sanyalsunny111.github.io/posts/2026-01-15-post1-looped-gpt/) to be a starting point for this work. One phrase that I liked in that post was the idea of `depth recurrence`. In his work, Sunny uses the concept of `reverse residual connection`-- a mechanism that feeds the representation from the final transformer block, back into the input. His idea is to use this feedback to allow the model to iteratively refine its activations over multiple passes. 

![ALT](images_readme/forward_pass_code_sunny.png)

Or in a more visual manner, we have something like this:

![ALT](images_readme/forward_pass_looped_gpt.svg)

So, this is the essence of `depth recurrence` and `Backpropagation Through Depth`. We do not add any new params to the model. But we just have the model reuse the layers end-to-end to adjust the activations. The hypothesis of Sunny is that the looping helps early layers of the model to process information received from the deeper layers. That probably helps. Also, he hypothesizes that the looping acts as smoothing operator for the loss landscape during training. And probably that improves generalization performance. 

But this is not the first time anyone tried recurrence. I think, this idea is very similar to the idea of [`Universal Transformers`](https://arxiv.org/pdf/1807.03819).   

## Revisiting Universal Transformers

~~It is a shame that I could not really fully understand the brilliance in the idea of universal transformers~~. The idea ~~was almost~~ exactly as what Sunny has -- a;;pw recursion inside the model so that the representations can be refined multiple times until it stabilizes. 

$$
H^{(t+1)} = \text{LayerNorm}( H^{(t)} + \text{MHA}(H^{(t)}))
$$
$$
H^{(t+1)} = \text{LayerNorm}( H^{(t)} + \text{Transition}(H^{(t)}))
$$

Here, Transition refers to a position-wise feedforward or convolutional module. ~~The question is, what purpose does it serve? The original paper probably does not explain in detail.~~ So, the idea is pretty simple -- have a module predict the `halting probability`. In other words, that module would decide the number of times the network should loop a layer. But let us (re)look at the formal structure of UTs.

### Encoder
Say, we have an input sequence of length _m_. So, for a model with a hidden dimension of size _d_, we have the embeddings for that sequence as 
$$
\text{H}_0 \in \mathbb{R}^{m \times d}
$$
UT makes use of the original self-attention formulation by Vaswani et al. to have:
$$
\text{ATTENTION}(Q,K,V) = \text{SOFTMAX}\left(\frac{QK^{T}}{\sqrt{d}}\right)V
$$
The authors use the multi-head self-attention with _k_ heads. So:
$$
\text{MultiHeadSelfAttention}(H^{t}) = \text{CONCAT}\left(\text{head}_0,\text{head}_1,...,\text{head}_k\right)W^{O}
$$
where
$$
\text{head}_i = \text{ATTENTION}\left(\text{H}^{t}{\text{W}_i}^{Q},\text{H}^{t}{\text{W}_i}^{K},\text{H}^{t}{\text{W}_i}^{V}\right)
$$
Here 
$$
\text{}W^{Q} \in \R^{d \times {\frac{d}{k}}}, \text{}W^{K} \in \R^{d \times {\frac{d}{k}}}, \text{}W^{V} \in \R^{d \times {\frac{d}{k}}}
$$


So, at some step *t*, the UT computes the revised representation for the _m_ input positions as:
$$
\text{H}^{t} = \text{LayerNorm}\left(\text{A}^{t}+\text{TRANSITION}\left(\text{A}^{t}\right)\right)
$$
where 
$$
\text{H}^{t} \in \R^{m \times d} \space \text{and} \space \text{A}^{t}
$$
represents the previous layer representation.

The *TRANSITION* function here refers to either a convolution layer or a fully-connected layer. 

The decoder used the same mechanism. 

## Dynamic Halting

The motivation for this was that certain symbols are usually more ambiguous than others. Hence, it makes sense to allocate more processing power to these symbols than others. The authors used Adaptive Computation Time (ACT) mechanism for modulating the number of compute steps need to process each symbol. This time was called *ponder time* in the paper. Note: there is a recent paper on ponder time. It works by having the a tiny shared linear layer with a sigmoid to output a scaler halting probability:

$$
p^{\left(t_i\right)} = \sigma \left(\text{W}_{h}{\text{H}_{i}}^{\left(t\right)} + b_{h} \right) \in \left(0,1\right)
$$

Each token keeps a cumulative sum of its halting probabilites across states, and halts at some step when the sum reaches or exceeds a threshold. Formally,
$$
{\text{P}_i}^{\left(t\right)} = \sum_{k=1}^{t} {\text{p}_i}^{\left(k\right)}
$$

Finally, rather than just taking the hidden state from the last step, the token's final output is a **weighted average** of its hidden states across every step it ran:

$$
H_i^{\text{final}} = \left(\sum_{t=1}^{N_i - 1} p_i^{(t)} H_i^{(t)}\right) + R_i H_i^{(N_i)}
$$

So, this makes sense. 

## Adaptive Computation Time (ACT)

The great Alex Graves proposed this, and then, others adopted it for building cool stuff. The apporach was to augment the output of a network with a sigmoidal ~halting unit~ whose activation determines the probability that the computation should continue. Graves says that a stochastic alternative to this would be to halt or continue according to binary samples drawn from the halting distribution. 

And this is the core of the Adaptive Computation Time algorithm. *Now, one thing that I could not but help notice here was Graves' mention of work on scene understanding using recurrent nets that use a similar halting mechanism of sorts. Can that help us so better?*

Quick Note: What if we kinda took the information geometry of the activations through the loops to decide on a stoppage point?


## Hierarchical Reasoning Models

This was another `recent` paper that I got interested in, because of how they design their system. The paper mentions that they do spatio-temporal prcoessing of the data. I want to understand it a bit further. I will quote from the paer where they say that the ``HRM is designed to significantly increase the effective computational depth``. They do that using two coupled recurrent modules: a high-level (H) module for abstract, deliberate reasoning, and a low-level (L) module for fast, detailed computations. This sounds awfully similar to the idea of System-1 and System-2 by Kahnemann. But let's understnad the multi-timescale oscillation idea that was translated to be used for NNs. 

The authors propose two different kind of loops:
    - _N_ High-Level (H) updates
    - _T_ Low-Level (L) updates.

This gives the model a total of 