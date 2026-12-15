"""
@author Thomas Torres
@date 12/15/26

Source code for running tests on ECPA paper on Test A  
Compares the following models with different latent lengths on the wikitext-103 dataset:

    * PerceiverAR
    * DoubleAttention
    * CompressedDoubleAttention
    * sSplitAttention
"""

import os 
import subprocess


latent_lens = [768,512,256]
models = ["PerceiverAR","DoubleAttention","CompressedDoubleAttention", "sSplitAttention"]

"""
Full config spec:

In Configuration A, a
sequence length of 1024 is used with an embedding size of 512, with
8 heads and 8 layers.

The s-Split Double Attention PerceiverAR uses
a segment size of s = 256 with latent sizes of 256 and 512. It uses a
segment size of 128 when the latent length is 768. The Compressed
Double Attention PerceiverAR compresses the history component to
size 128. 
"""

#make sure proper directories exist for logging for this

log_file_dir : str = "log_config_a"
os.system(f"mkdir {log_file_dir}")

#begin actual model eval 
for model in models: 
    for l in latent_lens: 

        #10,000 iterations are chosen for training strictly due to time limits when i was running this code 
        #i.e. i didn't have enough time to run the required 200,000 computations
        command_python : str = f"python3 ECPTransformer_main.py --sequence_length=1024 --dim=512 --layer=8 --heads=8 --net={model} --latent_length={l} --num_iterations=10000 --config_a_test=true"

        #handle unique param case of ssplit attention
        if model == "sSplitAttention":


            if l == 256 or l == 512: 
                #we want to have each segment here be 256 of size 
                #1024/4=256
               num_segments=4
               command_python+=f" --num_segments={num_segments}"

            #the case for 768 is already ensured by defaults for this test in split attention
        
        # --config_a_test=true and slight modifications to main make the double attention's compute 
        # done in main now 

        log : str = f"{log_file_dir}/{model}_{l}_output.txt"
        print(f"Running: {model} with l={l}")
        subprocess.run(command_python, shell=True)
