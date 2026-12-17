# CSC 492 - Final Project, Efficient Context Propagating Perceiver

# Efficient Context Propagating Perceiver

Code for the paper, *"Efficient Context Propagating Perceiver Architectures for Auto-Regressive Language Modeling"*: [Paper here](https://arxiv.org/abs/2412.06106).

## Reconstruction and Results
The purpose of this test is to attempt a replication of the perplexity figures for

the ECP model using $12$, $18$, and $24$, and PerceiverAR of $60$ layers. The figures used to run this test in the paper are:

* `sequence_length`$=2048$
* `num_segments`$=8=2048/256$
* `sequence_length`$=2048$
* `dim`$=768$
* `heads`= 6

And then the layer amount depends upon the test and model used. The above parameters are actually the default parameters in the code, so when running the model the only thing which needs to be configured is the layer size.

My results are heavily skewed due to limited compute access. I began training earlier, but the model didn't save after $8$ hours of training. I also ran the model using incorrect parameters initially, namely using a latent length of $1024$ and also setting the number of segments to $256$ instead of $8$.

 On Sunday the 13th of December 2026, UnityHPC stopped new jobs from being created. Furthermore I spent $10$$ for access to Google Colab premium and their GPUs, however Colab wasn't able to allocate any high VRAM GPUs to run this particular job, so I eventually spent $150$$ or more on high end GPUs on runpod, which yielded significantly better results on their H100 SXM, H200 SXM, B200 NVIDIA GPUs.  

Practically this means I could not continue to run code on the unity cluster, so my results have a much higher end perplexity score and reflect a lower total score due to a lower amount of training resources being available. I also recorded the results in the `.txt` log files to verify where these numbers came from. Due to time constraints and the total amount of money put into Runpod, I wasn't able to finish the computations to the full $10,000$ iterations. In the case where the figures differ from $10,000$, perplexity values are attached with a note of the total number of iterations done.  

#### My Results
The perplexity figures provided only come from $10,000$ iterations on the `wikitext-103` dataset:

Configuration A Table 
How to run: 

#### Table 1 - wikitext103

#### Config A

| Latent Size | PerceiverAR | DoubleAttention | CompressedDoubleAttention | $s$-SplitAttention |
| ----------- | ----------- | --------------- | ------------------------- | ------------------ |
| 768         | $53.2705$   | $47.7805$       | $56.0253$                 | $56.4022$          |
| 512         | $63.6113$   | $55.6241$       | $96.8676$                 | $65.7515$          |
| 256         | $84.250$    | $76.2950$       | $130.7762$                | $87.3892$          |
### Config B 

| Latent Size | PerceiverAR | DoubleAttention | CompressedDoubleAttention | $s$-SplitAttention |
| ----------- | ----------- | --------------- | ------------------------- | ------------------ |
| 1024        | $42.9858$   | $35.5830$       | $66.5212$                 | $46.5695$          |

### Config C 

| Latent Size | PerceiverAR | DoubleAttention | CompressedDoubleAttention | $s$-SplitAttention |
| ----------- | ----------- | --------------- | ------------------------- | ------------------ |
| 1024        | $41.4818$   | $36.8493$       | $91.3500^{\dagger}$       | $47.3184$          |

$^{\dagger}$ Figure achieved with $\approx6900$ iterations, $< 10,000$. Did not have enough time to finish the computation.

#### Table 2 - wikitext103

| Layer Count | $12$      | $18$      | $24$      | Perceiver-AR $60$ Layers |
| ----------- | --------- | --------- | --------- | ------------------------ |
| Model Size  | $130$ M   | $172$ M   | $215$ M   | $434$ M                  |
| Perplexity  | $32.4776$ | $28.4562$ | $26.6087$ | $26.1848^{^{\dagger}}$   |

The perceiver AR figure only got to $\approx 7100$ iterations. If more iterations would be done across all models the results of Table 2 would look more like the paper's. 

`--layer=12` was trained with $10241$ iterations 
`--layer=18` was trained with $10100$ iterations 
`--layer=24` was trained with $10000$ iterations 


In order to see how this code was run, look at the `Instruction for Running Code` section beneath:

## Instructions for Running Code
1. Ensure that you have an NVIDIA Cuda GPU which meets requirements outlined in `Requirements and Software Installation`.
2. Install the packages with their associated version for Python `3.12.6`

3. Clone this repository into a directory with the command:
 `git clone https://github.com/ThomasTorres2024/ECPTransformer`

4. Create directories `checkpoint` and `data` inside of `ECPTransformer`
5. Download the data above in the `Data` section. Move the $2$ zip files into `ECPTransformer/data/` and unzip both

6. To recreate the tests in Config A, Config B, and Config C run the following command associated with each test: 

	* `python3 run_a_tests.py`
	* `python3 run_b_tests.py`
	* `python3 run_c_tests.py`

7. To recreate the differnt tests seen in the paper run the following command for each test that is desired to run:

    * `python3 ECPTransformer_main.py --layers=24`
    * `python3 ECPTransformer_main.py --layers=18`
    * `python3 ECPTransformer_main.py --layers=12`
    *  `python3 ECPTransformer_main.py --net=PerceiverAR --layers=60`


#### NOTE  -- Resuming Training
If something interrupts the model from being trained, you can save the model by using another parameter, `--resume=true`. If your model persisted after $5000>$ iterations, your model will be saved to `checkpoints/`. 

You will need to find which model you were working with and move/copy it to your working directory in order to execute your code. 

# Requirements 
In order to run the code, an NVIDIA GPU with CUDA needs to be available on the system with more than $24$ (likely $30$) gigabytes of VRAM. I want __not__ able to run ECPAttention with less than $48$ gigabytes of VRAM, however I am  not sure of the minimum ram requirements.

An NVIDIA a100 and l40s was capable of running the tests used in the paper. The test was also run with $\approx 20$ gigabytes of normal RAM. 

# Software Installation
Python `3.12.6` was used to run the code.

The following dependencies are necessary and were installed with `Conda` (you can install and run them through your preferred package manager):

#### Unity HPC Cluster Parameters

| Name         | Version | Build                      | Channel     |
| ------------ | ------- | -------------------------- | ----------- |
| pytorch      | 2.6.0   | cpu_mkl_py312_h6a7998d_104 | conda-forge |
| torchvision  | 0.21.0  | cpu_py312_h11dcf35_1       | conda-forge |
| tqdm         | 4.70.1  | pyhfa0c392_0               | conda-forge |
| transformers | 4.57.6  | pyhd8ed1ab_1               | conda-forge |
| numpy        | 2.5.4   | py312he827f4e_0            | conda-forge |
| einops       | 0.8.2   | pyhd8ed1ab_0               | conda-forge |

On runpod I used different package versions: 

#### Runpod Parameters

* `torch 2.8.0+cu129`
* `torchvision 0.23.0+cu129`
* `tqdm 4.70.2`
* `transformers 5.27.1`
* `numpy 2.5.4`
* `einops 0.8.2`


# Comments and Documentation of the Code

In order to distinguish my comments from the already existing comments, I denote them with 3 hashtags, whereas the original comments only have 1 hashtag. For instance this would be a comment I left:

```

### Comment from student

```

And this is an original comment made by the authors of the paper:

```

# Original Comment

```

Some sections were fairly self documenting, but I included comments for every document,
even if they seemed redundant to show that I looked at everything. 
