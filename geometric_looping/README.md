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

It is a shame that I could not really fully understand the brilliance in the idea of universal transformers. The idea was almost exactly as what Sunny has -- a;;pw recursion inside the model so that the representations can be refined multiple times until it stabilizes. 

$$
H^{(t+1)} = LayerNorm( H^{(t)} + MHA(H^{(t)}))
$$
$$
H^{(t+1)} = LayerNorm( H^{(t)} + Transition(H^{(t)}))
$$

Here, Transition refers to a position-wise feedforward or convolutional module. ~~The question is, what purpose does it serve? The original paper probably does not explain in detail.~~ So 