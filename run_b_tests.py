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

The Compressed
Double Attention PerceiverAR compresses the history component to
size 128. In Configuration B, the embedding size is 768, with 6 heads
per layer and 6 layers. In this configuration, a sequence length of 2048 is used, with a latent length of 1024.

The s-Split Double Attention PerceiverAR uses a segment size of 512. In Configuration A
and B, each model is trained for 200,000 iterations with a starting
learning rate of 2 × 10−4

"""

#make sure proper directories exist for logging for this

log_file_dir : str = "log_config_b"
os.system(f"mkdir {log_file_dir}")

#begin actual model eval 
for model in models: 
    for l in latent_lens: 

        #2048 seq length is default no need to specify it 
        #10,000 iterations are chosen for training strictly due to time limits when i was running this code 
        #i.e. i didn't have enough time to run the required 200,000 computations
        command_python : str = f"python3 ECPTransformer_main.py --dim=768 -- --layer=6 --heads=6 --net={model} --latent_length={l} --num_iterations=1e4 --config_b_test=true"

        #handle unique param case of ssplit attention
        if model == "sSplitAttention":
            #2048/4=512
            command_python+=f" --num_segments=4"
        
        #case for double attention is manually toggled in code since i dont want to 

        log : str = f"{log_file_dir}/{model}_{l}_output.txt"
        print(f"Running: {model} with l={l}")
        subprocess.run(command_python, shell=True)