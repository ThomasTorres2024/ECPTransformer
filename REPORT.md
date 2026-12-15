
I. Describe the main algorithm/contribution of the paper?

The "Efficient Context Propagating Perceiver Attention" is a subquadratic transformer architecture building off of the Perceiver-AR transformer model. It empirically demonstrated   The attention model splits the data of an original sentence into $n$ segments of size $s$. Each $s$ many elements is cut in half into $\frac{s}{2}$ segments forming $2$ "PAR Blocks" The first half block uses standard attention, and then the remaining blocks share their attention with their neighbors (TODO: HOW???) using LongLoRA. As more layers are added on, the segmented sections of data gain a more global attention coming much closer to the original. Only $12.5$% of the total Attention's computation is utilized and delivers lower Perplexity for the ECP with $l=24$ than the Perceiver-AR on the PG19 and Wikitext103 datasets. 

II. Describe which part of the paper you recreated in your Github code? 

I recreated the configuration tables of A,B, C, and the wikitext-103 dataset for table $2$. 
I recreated the test case for the ECPA versus the Perceiver-AR on the wikitext-103 dataset. I attempted to recreate the perplexity scores for each model. $3$ ECPA models were trained with layers of size $12$, $18$, ans $24$ respectively. Every ECPA model trained with an embedding dimension of $768$, $6$ heads, $8$ segments of size $256$. I made slight modifications to the main function in order to run the results in configuration tables A,B, and C. (TODO: Explain these???)
Due to time constraints, I did not run all iterations for each model and only did a fraction of the iterations -- just enough to represent the main idea from the paper. 

III. Describe the challenges and difficulties you faced in re-creating the results? 

Running ECPA and the Perceiver-AR on Wikitext-103 required tremendous compute and likely $48$ GB minimum of VRAM. High VRAM models struggled to produce even $>8000$ testing iterations over an $8$ hour job on the Unity HPC cluster.  Due to the HPC Unity Cluster emergency maintenance on December 13th, getting sufficient time to train was difficult. $10$$ worth of Google Colab proved to be fruitless, and the remainder of the tests were run on $\approx 100$$ worth of compute on Runpod's H100 SXM and H200 SXM GPUs. 

IV. Describe which of the lectures in this class helped you the most in being prepared to do the project? 

Some of the lectures in the course which most helped me included lectures on improving the computational efficency of attention, LongLoRA and Longformer, and the ideas of global context and receptive fields.The series of lectures on alternative transformer architectures such as the Linformer, Performer, Longformer, PerceiverAR, and the like helped established context for an entire field of research on reducing computational complexity of LLMs without forking over too much quality. The lectures on LongLoRA and the Longformer have similar attention computation which is tranfered over to this current model, as it builds upon LongLoRA's ideas. The notion of a receptive field from initial lectures on CNNs and maintaining over global context of different words in an input 

Since it is only 1 page, do not use AI (also because AI will incorrectly answer question 4 since it was not sitting in
