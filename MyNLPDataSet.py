"""
@author Kaleel Mahmood
@date 12/13/26

Abstract class representation of an NLP dataset.
"""

import torch
from torch.utils.data import Dataset

### Object representing an NLP dataset. Allows user to access the 
### length of each sequence in the dataset, and a full representation of the data itself. 
class MyNLPDataSet(Dataset):


    ### initialize object basic constructor
    def __init__(self, data, seq_len):
        super().__init__()
        self.data = data
        self.seq_len = seq_len

    ### Randomly obtain item from the dataset by genrating a random number. 
    ### Then, send the resulting random entry to the CUDA device being used 
    ### to train. 
    def __getitem__(self, index):
        rand_start = torch.randint(0, self.data.size(0) - self.seq_len - 1, (1,)) 
        full_seq = self.data[rand_start: rand_start + self.seq_len + 1].long()
        return full_seq.cuda()

    ### Length of data set 
    def __len__(self):
        return self.data.size(0) // self.seq_len