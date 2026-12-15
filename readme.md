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
* `heads`=$6$

And then the layer amount depends upon the test and model used. The above parameters are actually the default parameters in the code, so when running the model the only thing which needs to be configured is the layer size.

My results are heavily skewed due to limited compute access. I began training earlier, but the model didn't save after $8$ hours of training. I also ran the model using incorrect parameters initially, namely using a latent length of $1024$ and also setting the number of segments to $256$ instead of $8$.

 On Sunday the 13th of December 2026, UnityHPC stopped new jobs from being created. Furthermore I spent $10$$ for access to Google Colab premium and their GPUs, however Colab wasn't able to allocate any high VRAM GPUs to run this particular job, so I eventually spent $40$$ on high end GPUs on runpod, which yielded significantly better results on their H100 SXM and H200 SXM NVIDIA GPUs. 

Practically this means I could not continue to run code on the unity cluster, so my results have a much higher end perplexity score and reflect a lower total score due to a lower amount of training resources being available 

#### My Results
The perplexity figures provided only come from $10,000$ iterations on the `wikitext-103` dataset:

Configuration A Table 
How to run: 

For normal __perceiver ar__
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=PerceiverAR --latent_length=768
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=PerceiverAR --latent_length=512
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=PerceiverAR --latent_length=256

latent length of 768
```
0it [00:45, ?it/s, saving best model - perplexity=tensor(55.8926, device='cuda:0')]----------saving model-----------------
0it [01:28, ?it/s, saving best model - perplexity=tensor(54.9173, device='cuda:0')]----------saving model-----------------                                 | 232/491000 [00:40<22:57:51,  5.94it/s]
0it [02:10, ?it/s, saving best model - perplexity=tensor(54.1799, device='cuda:0')]----------saving model-----------------                                 | 481/491000 [01:23<22:51:11,  5.96it/s]
0it [02:53, ?it/s, saving best model - perplexity=tensor(53.5255, device='cuda:0')]----------saving model-----------------                                 | 736/491000 [02:06<22:25:21,  6.07it/s]
0it [03:26, ?it/s, training loss=3.9201, iteration=10200]                                                                                                  | 986/491000 [02:49<22:45:08,  5.98it/s]^training:   0%|▎                                                                                                                                          | 1238/491000 [03:32<23:23:25,  5.82it/s]
```


For __DoubleAttention__
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=DoubleAttention --latent_length=768
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=DoubleAttention --latent_length=512
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=DoubleAttention --latent_length=256

For __DoubleAttention__
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=DoubleAttention --latent_length=768
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=DoubleAttention --latent_length=512
python3 ECPTransformer_main.py --dim=512 --layer=8 --heads=8 --net=DoubleAttention --latent_length=256

#### Table 1 - wikitext103

#### Config A

| Latent Size | PerceiverAR | DoubleAttention | CompressedDoubleAttention | $s$-SplitAttention |
| ----------- | ----------- | --------------- | ------------------------- | ------------------ |
| 768         |             |                 |                           |                    |
| 512         |             |                 |                           |                    |
| 256         |             |                 |                           |                    |
### Config B 

| Latent Size | PerceiverAR | DoubleAttention | CompressedDoubleAttention | $s$-SplitAttention |
| ----------- | ----------- | --------------- | ------------------------- | ------------------ |
| 1024        |             |                 |                           |                    |


### Config C 

| Latent Size | PerceiverAR | DoubleAttention | CompressedDoubleAttention | $s$-SplitAttention |
| ----------- | ----------- | --------------- | ------------------------- | ------------------ |
| 1024        |             |                 |                           |                    |

#### Table 2 - wikitext103

| Layer Count | $12$      | $18$      | $24$      | Perceiver-AR $60$ Layers |
| ----------- | --------- | --------- | --------- | ------------------------ |
| Model Size  | $130$ M   | $172$ M   | $215$ M   |                          |
| Perplexity  | $32.4776$ | $28.4562$ | $26.6087$ |                          |





```
count of parameters in the model =  129.607492  million
0it [04:52, ?it/s, saving best model - perplexity=tensor(31.7230, device='cuda:0')]----------saving model-----------------                             | 389/491900 [04:50<95:35:33,  1.43it/s]
0it [07:52, ?it/s, saving best model - perplexity=tensor(31.2626, device='cuda:0')]----------saving model-----------------                             | 641/491900 [07:50<94:03:58,  1.45it/s]
0it [10:54, ?it/s, saving best model - perplexity=tensor(30.8153, device='cuda:0')]----------saving model-----------------                             | 891/491900 [10:41<94:36:05,  1.44it/s]
0it [13:55, ?it/s, saving best model - perplexity=tensor(30.7646, device='cuda:0')]----------saving model-----------------                            | 1146/491900 [13:45<94:16:00,  1.45it/s]
0it [16:55, ?it/s, saving best model - perplexity=tensor(30.1478, device='cuda:0')]----------saving model-----------------                            | 1397/491900 [16:46<94:33:46,  1.44it/s]
0it [19:57, ?it/s, saving best model - perplexity=tensor(29.8312, device='cuda:0')]----------saving model-----------------                            | 1646/491900 [19:47<94:57:13,  1.43it/s]
0it [22:59, ?it/s, saving best model - perplexity=tensor(29.6889, device='cuda:0')]----------saving model-----------------                            | 1894/491900 

[22:47<95:47:02,  1.42it/s]
0it [26:03, ?it/s, saving best model - perplexity=tensor(29.3331, device='cuda:0')]----------saving model-----------------                            | 2141/491900 [26:00<95:30:37,  1.42it/s]
0it [29:05, ?it/s, saving best model - perplexity=tensor(28.9428, device='cuda:0')]----------saving model-----------------                            | 2391/491900 [28:52<95:25:00,  1.43it/s]
0it [32:06, ?it/s, saving best model - perplexity=tensor(28.7323, device='cuda:0')]----------saving model-----------------                            | 2646/491900 [31:56<94:20:22,  1.44it/s]
0it [35:07, ?it/s, saving best model - perplexity=tensor(28.4578, device='cuda:0')]----------saving model-----------------                            | 2895/491900 [34:56<94:36:10,  1.44it/s]
0it [38:08, ?it/s, saving best model - perplexity=tensor(28.0357, device='cuda:0')]----------saving model-----------------                            | 3144/491900 [37:56<94:29:17,  1.44it/s]
0it [41:09, ?it/s, saving best model - perplexity=tensor(27.9710, device='cuda:0')]----------saving model-----------------                            | 3393/491900 [40:57<94:31:35,  1.44it/s]
0it [44:10, ?it/s, saving best model - perplexity=tensor(27.6179, device='cuda:0')]----------saving model-----------------                            | 3641/491900 [44:10<94:46:38,  1.43it/s]
0it [50:10, ?it/s, saving best model - perplexity=tensor(27.3925, device='cuda:0')]----------saving model-----------------                            | 4141/491900 [50:10<93:35:05,  1.45it/s]
training:   1%|▎                                      | 4388/491900 [52:56<98:01:45,  1.38it/s]^C
Traceback (most recent call last):                    | 4376/491900 [52:47<94:06:11,  1.44it/s]
  File "/ECPTransformer/ECPTransformer_main.py", line 366, in <module>
```

```
:20<131:58:44,  1.04it/s]
0it [18:39, ?it/s, saving best model - perplexity=tensor(35.3701, device='cuda:0')]----------saving model-----------------%|                                                   | 1093/494600 [18:22<133:04:26,  1.03it/s]
0it [22:55, ?it/s, saving best model - perplexity=tensor(34.6396, device='cuda:0')]----------saving model-----------------%|▏                                                  | 1343/494600 [22:50<134:34:58,  1.02it/s]
0it [27:12, ?it/s, saving best model - perplexity=tensor(33.6545, device='cuda:0')]----------saving model-----------------%|▏                                                  | 1593/494600 [27:10<134:10:00,  1.02it/s]
0it [31:27, ?it/s, saving best model - perplexity=tensor(33.3594, device='cuda:0')]----------saving model-----------------%|▏                                                  | 1843/494600 [31:10<134:20:35,  1.02it/s]
0it [35:43, ?it/s, saving best model - perplexity=tensor(32.6135, device='cuda:0')]----------saving model-----------------%|▏                                                  | 2094/494600 [35:40<134:21:49,  1.02it/s]
0it [39:56, ?it/s, saving best model - perplexity=tensor(31.9067, device='cuda:0')]----------saving model-----------------
0it [44:08, ?it/s, saving best model - perplexity=tensor(31.3375, device='cuda:0')]----------saving model-----------------
0it [48:21, ?it/s, saving best model - perplexity=tensor(30.8536, device='cuda:0')]----------saving model-----------------
0it [52:33, ?it/s, saving best model - perplexity=tensor(30.2839, device='cuda:0')]----------saving model-----------------
0it [56:44, ?it/s, saving best model - perplexity=tensor(29.7444, device='cuda:0')]----------saving model-----------------
0it [1:00:56, ?it/s, saving best model - perplexity=tensor(29.3911, device='cuda:0')]----------saving model-----------------
0it [1:05:07, ?it/s, saving best model - perplexity=tensor(29.1875, device='cuda:0')]----------saving model-----------------
0it [1:09:20, ?it/s, saving best model - perplexity=tensor(28.8256, device='cuda:0')]----------saving model-----------------
0it [1:13:31, ?it/s, saving best model - perplexity=tensor(28.6267, device='cuda:0')]----------saving model-----------------
0it [1:17:45, ?it/s, saving best model - perplexity=tensor(28.4562, device='cuda:0')]----------saving model-----------------
training:   1%|▍                                                | 4785/494600 [1:20:45<137:47:23,  1.01s/it]^C
Traceback (most recent call last):                              | 4777/494600 [1:20:37<132:35:32,  1.03it/s]
  File "/ECPTransformer/ECPTransformer_main.py", line 366, in <module>
    sys.exit(int(main() or 0))
                 ^^^^^^
  File "/ECPTransformer/ECPTransformer_main.py", line 307, in main
    loss.backward()
  File "/usr/local/lib/python3.12/dist-packages/torch/_tensor.py", line 631, in backward
    torch.autograd.backward(
  File "/usr/local/lib/python3.12/dist-packages/torch/autograd/__init__.py", line 381, in backward
    _engine_run_backward(
  File "/usr/local/lib/python3.12/dist-packages/torch/autograd/graph.py", line 869, in _engine_run_backward
    return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
KeyboardInterrupt
0it [1:20:45, ?it/s, training loss=3.2909, iteration=10100]
```


```
                                                               training:   1%|▊                                                                                             training:   1%|▊    0it [1:11:05, ?it/s, saving best model - perplexity=tensor(30.3057, device='cuda:0')]----------saving model-----------------   | 3169/495700 [1:10:12<174:33:46,  1.28s/it]
0it [1:16:36, ?it/s, saving best model - perplexity=tensor(29.6700, device='cuda:0')]----------saving model-----------------                       | 3193/495700 [1:11:00<174:17:10,  1.27s/it]
0it [1:22:09, ?it/s, saving best model - perplexity=tensor(29.4660, device='cuda:0')]----------saving model-----------------                       | 3443/495700 [1:16:30<173:55:25,  1.27s/it]
0it [1:27:40, ?it/s, saving best model - perplexity=tensor(28.8180, device='cuda:0')]----------saving model-----------------                       | 3693/495700 [1:22:00<173:27:52,  1.27s/it]
0it [1:33:13, ?it/s, saving best model - perplexity=tensor(28.5163, device='cuda:0')]----------saving model-----------------                       | 3949/495700 [1:27:40<173:20:10,  1.27s/it]
0it [1:38:45, ?it/s, saving best model - perplexity=tensor(28.1929, device='cuda:0')]----------saving model-----------------                       | 4199/495700 [1:33:10<174:37:41,  1.28s/it]
0it [1:44:14, ?it/s, saving best model - perplexity=tensor(27.8704, device='cuda:0')]----------saving model-----------------                       | 4449/495700 [1:38:40<172:15:08,  1.26s/it]
0it [1:49:45, ?it/s, saving best model - perplexity=tensor(27.5814, device='cuda:0')]----------saving model-----------------                       | 4699/495700 [1:44:10<171:42:02,  1.26s/it]
0it [1:55:16, ?it/s, saving best model - perplexity=tensor(27.1158, device='cuda:0')]----------saving model-----------------                       | 4949/495700 [1:49:40<172:36:42,  1.27s/it]
0it [2:00:49, ?it/s, saving best model - perplexity=tensor(26.9399, device='cuda:0')]----------saving model-----------------                       | 5199/495700 [1:55:01<173:18:03,  1.27s/it]
0it [2:06:21, ?it/s, saving best model - perplexity=tensor(26.6087, device='cuda:0')]----------saving model-----------------                       | 5443/495700 [2:00:40<172:28:02,  1.27s/it]
0it [2:10:35, ?it/s, training loss=3.4572, iteration=10200]                                                                                        | 5699/495700 [2:06:20<171:43:56,  1.26s/it]^training:   1%|█▌                                                                                                                                  | 5920/495700 [2:10:59<180:36:47,  1.33s/it]
Traceback (most recent call last):
  File "/ECPTransformer/ECPTransformer_main.py", line 366, in <module>
```

#### Original Results
| Layer Count | $12$    | $18$      | $24$    | Perceiver-AR $60$ Layers |
| ----------- | ------- | --------- | ------- | ------------------------ |
| Model Size  | $130$ M | $172$ M   | $215$ M |                          |
| Perplexity  | $29.3$  | $28.4562$ |         |                          |

4300 base iterations for $24$ layers 

`--layer=12` was trained with $10241$ iterations, 
`--layer=18` was trained with $10100$ iterations, 
`--layer=24` was trained with $10000$ iterations, 

The results of my experiment in model size match and 


In order to see how this code was run, look at the `Instruction for Running Code` section beneath:

## Instructions for Running Code
1. Ensure that you have an NVIDIA Cuda GPU which meets requirements outlined in `Requirements and Software Installation`.
2. Install the packages with their associated version for Python `3.12.6`

3. Clone this repository into a directory with the command:
 `git clone https://github.com/ThomasTorres2024/ECPTransformer`

4. Create directories `checkpoint` and `data` inside of `ECPTransformer`
5. Download the data above in the `Data` section. Move the $2$ zip files into `ECPTransformer/data/` and unzip both
6. To recreate the differnt tests seen in the paper run the following command for each test that is desired to run:
* `python3 ECPTransformer_main.py --layers=24`
* `python3 ECPTransformer_main.py --layers=18`
* `python3 ECPTransformer_main.py --layers=12`

#### NOTE  -- Resuming Training
If something interrupts the model from being trained, you can save the model by using another parameter, `--resume=true`. If your model persisted after $5000>$ iterations, your model will be saved to `checkpoints/`. 

You will need to find which model you were working with and move/copy it to your working directory in order to execute your code. 

# Requirements 
In order to run the code, an NVIDIA GPU with CUDA needs to be available on the system with more than $24$ (likely $30$) gigabytes of VRAM. I want __not__ able to run ECPAttention with less than $48$ gigabytes of VRAM, however I am  not sure of the minimum ram requirements.

An NVIDIA a100 and l40s was capable of running the tests used in the paper. The test was also run with $\approx 20$ gigabytes of normal RAM. 

# Software Installation
Python `3.12.6` was used to run the code.

The following dependencies are necessary and were installed with `Conda` (you can install and run them through your preferred package manager):

| Name         | Version | Build                      | Channel     |
| ------------ | ------- | -------------------------- | ----------- |
| pytorch      | 2.6.0   | cpu_mkl_py312_h6a7998d_104 | conda-forge |
| torchvision  | 0.21.0  | cpu_py312_h11dcf35_1       | conda-forge |
| tqdm         | 4.70.1  | pyhfa0c392_0               | conda-forge |
| transformers | 4.57.6  | pyhd8ed1ab_1               | conda-forge |
| numpy        | 2.5.4   | py312he827f4e_0            | conda-forge |
| einops       | 0.8.2   | pyhd8ed1ab_0               | conda-forge |

# Comments and Documentation of the Code

In order to distinguish my comments from the already existing comments, I denote them with 3 hashtags, whereas the original comments only have 1 hashtag. For instance this would be a comment I left:

```

### Comment from student

```

And this is an original comment made by the authors of the paper:

```

# Original Comment

```
