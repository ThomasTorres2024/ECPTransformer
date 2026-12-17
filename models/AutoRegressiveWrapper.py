"""
@author Kaleel Mahmood
@date 12/12/26

Main funciton for ECP transformer. 
"""

import torch
from torch import nn
import torch.nn.functional as F

# ---------top k from logits, logits = layer before softmax
def top_k(logits, thres = 0.9):
    k = int((1 - thres) * logits.shape[-1]) 
    val, ind = torch.topk(logits, k)
    probs = torch.full_like(logits, float('-inf')) # fill probs=[1,256] with -inf
    probs.scatter_(1, ind, val) # 1=dim, it will fill probs with val at ind location
    return probs                # i.e., top 25 locations will have values, rest -inf

### Class representing the utilities to do text generation for a model, 
### and forward propagate in the network 
class AutoRegressiveWrapper(nn.Module):
    def __init__(self, net, latent_len, segment_len, pad_value = 0):
        super().__init__()
        self.pad_value = pad_value
        self.model = net
        self.max_seq_len = net.sequence_len
        self.segment_len = segment_len
        self.latent_len = latent_len

    ### Performs text generation for a given language model 
    ### And some provided start token. 
    @torch.no_grad()
    def generate(self, start_tokens, seq_len, eos_token = None, temperature = 1., filter_thres = 0.9):
        self.model.eval()
        device = start_tokens.device  # start tokens is the seed set of tokens
        num_dims = len(start_tokens.shape) 

        if num_dims == 1:
            start_tokens = start_tokens[None, :]    # add one more dimension

        ### extract last layer from the net as prev out
        b, t = start_tokens.shape   # In generation, batch=1
        prev_out = start_tokens  # e.g., [1x1024]


        ### actual text generation occurs in the loop
        ### we keep doing generation until we have a seq length
        ### of the same size in output, OR we reach a terminate token.
        for i in range(seq_len):    # seq_len = e.g., 1024


            x = prev_out[:, -self.max_seq_len:]  # x=(1, 1024); max_seq_len = 1024
            logits = self.model(x)[:, -1, :] # last token is used to determine predicted token
            filtered_logits = top_k(logits, thres = filter_thres)  

            ### This portion here converts the output vector in the next token sequence 
            ### To a probability vector via softmax, takes a max, and then finds the most likely vector
            ### in the model, this in turns gives our next word in the sequence. we repeat 
            ### until an EOS token is researched. 
            # top k logits will be kept, others changed to -inf.
            probs = F.softmax(filtered_logits / temperature, dim=-1)
            predicted_char_token = torch.multinomial(probs, 1) # (1x1)
            out = torch.cat((prev_out, predicted_char_token), dim=-1)  
            prev_out = out

            if eos_token is not None and (predicted_char_token == eos_token).all():
                break

        out = out[:, t:]    # generated output sequence after the start sequence
        if num_dims == 1:
            out = out.squeeze(0)
        return out

    ### This is a forward propagation in any model done by feeding a vector of data into a neural net 
    def forward(self, x):

        ### xi -> x input, xo -> xoutput, the values we train against and use for backprop
        xi = x[:, :-1] # x is input of size seq_len+1, :-1 will make it seq_len 
        xo = x[:, -self.latent_len:]  # expected output in training is shifted one to the right

        ### actual forward pass 
        out =  self.model(xi)[:,-self.latent_len:,:]

        ###compute cross entropy loss on target using logits conversion
        ### 
        logits_reorg = out.reshape(-1, out.size(-1))    
        targets_reorg = xo.reshape(-1)
        loss = F.cross_entropy(logits_reorg, targets_reorg)#, ignore_index=-1)
        return loss
