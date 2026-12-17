"""
@author Thomas Torres
@date 12/15/26

Source code for running tests on ECPA paper on Test B  
Compares the following models with different latent lengths on the wikitext-103 dataset:

    * PerceiverAR
    * DoubleAttention
    * CompressedDoubleAttention
    * sSplitAttention
"""

import os 
import subprocess

latent_lens = [1024]
models = ["PerceiverAR","DoubleAttention","CompressedDoubleAttention", "sSplitAttention"]

"""
Full config spec:

Lastly, in Configuration C, an embedding
size of 768 is used and there are 6 heads per layer with a total of
6 layers. A sequence length of 2048 and a latent length of 1024 is
used. 

The s-Split Double Attention PerceiverAR uses a segment size
of 512 and the Compressed Double Attention PerceiverAR uses a
compression size of 256. 

Models in this configuration are trained for
500,000 iterations.

"""

#make sure proper directories exist for logging for this

log_file_dir : str = "log_config_c"
os.system(f"mkdir {log_file_dir}")

#begin actual model eval 
for model in models: 
    for l in latent_lens: 

        #i lowered the total number of iterations, i dont have enough time to run all iterations
        command_python : str = f"python3 ECPTransformer_main.py --dim=768 -- --layer=6 --heads=6 --net={model} --latent_length={l} --num_iterations=10000 --config_b_test=true"

        #handle unique param case of ssplit attention
        if model == "sSplitAttention":
            #2048/512=4
            command_python+=f" --num_segments=4"
        
        #case for double attention is manually toggled in code since i dont want to make a convoluted way
        #of handling it 

        log : str = f"{log_file_dir}/{model}_{l}_output.txt"
        print(f"Running: {model} with l={l}")
        subprocess.run(command_python, shell=True)