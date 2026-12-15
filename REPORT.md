(Draft)
I. Describe the main algorithm/contribution of the paper?
The "Efficient Context Propagating Perceiver Attention" is a subquadratic transformer architecture building off of the Perceiver-AR transformer model. It empirically demonstrated   The attention model splits the data of an original sentence into $n$ segments of size $s$. Each $s$ many elements is cut in half into $\frac{s}{2}$ segments forming $2$ "PAR Blocks" The first half block uses standard attention, and then the remaining blocks share their attention with their neighbors (HOW???) using LongLoRA. As more layers are added on, the segmented sections of data gain a more global attention coming much closer to the original. Only $12.5$% of the total Attention's computation is utilized and delivers lower Perplexity for the ECP with $l=24$ than the Perceiver-AR on the PG19 and Wikitext103 datasets. 

II. Describe which part of the paper you recreated in your Github code? 

I recreated the test case for the ECPA versus the Perceiver-AR on the wikitext-103 dataset. I attempted to recreate the perplexity scores for each model. $3$ ECPA models were trained with layers of size $12$, $18$, ans $24$ respectively. Every ECPA model trained with an embedding dimension of $768$, $6$ heads, $8$ segments of size $256$. 



III. Describe the challenges and difficulties you faced in re-creating the results? 

Running ECPA and the Perceiver-AR on Wikitext-103 required tremendous compute and likely $48$ GB minimum of VRAM. High VRAM models struggled to produce even $>8000$ testing iterations over an $8$ hour job on the Unity HPC cluster.  Due to the HPC Unity Cluster emergency maintenance on December 13th, getting sufficient time to train was difficult. Attempts before the shutdown were run on  I resumed training on Google Colab using an NVIDIA a100.   


IV. Describe which of the lectures in this class helped you the most in being prepared to do the project? 


Since it is only 1 page, do not use AI (also because AI will incorrectly answer question 4 since it was not sitting in
