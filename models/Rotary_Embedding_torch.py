"""
@author Kaleel Mahmood
@date 12/12/26

Rotary Embedding Implementation
"""

from inspect import isfunction
from math import pi, log

import torch
from torch import nn, einsum

from einops import rearrange, repeat

# helper functions

def exists(val):
    return val is not None


### Broadcasts vectors into usable form
### For rotary embeddings 
def broadcat(tensors, dim = -1):

    ###get tensors and make sure that they are of the same dimension
    num_tensors = len(tensors)
    shape_lens = set(list(map(lambda t: len(t.shape), tensors)))
    assert len(shape_lens) == 1, 'tensors must all have the same number of dimensions'

    ### if they are the same size get their length each 
    shape_len = list(shape_lens)[0]

    dim = (dim + shape_len) if dim < 0 else dim
    dims = list(zip(*map(lambda t: list(t.shape), tensors)))

    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]

    assert all([*map(lambda t: len(set(t[1])) <= 2, expandable_dims)]), 'invalid dimensions for broadcastable concatentation'

    max_dims = list(map(lambda t: (t[0], max(t[1])), expandable_dims))
    expanded_dims = list(map(lambda t: (t[0], (t[1],) * num_tensors), max_dims))
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*map(lambda t: t[1], expanded_dims)))

    tensors = list(map(lambda t: t[0].expand(*t[1]), zip(tensors, expandable_shapes)))

    return torch.cat(tensors, dim = dim)

# rotary embedding helper functions

### Builds other half of rotations
def rotate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)

    x = torch.stack((-x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')

### Given frequencies, apply a set of rotary embeddings 
### To some initial vector. Different from other methods since 
### Not learned, and also not computed since freqs are known
def apply_rotary_emb(freqs, t, start_index = 0):
    freqs = freqs.to(t)
    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim

    ### make sure that the dimensions will conform 
    assert rot_dim <= t.shape[-1], f'feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}'

    t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]
    t = (t * freqs.cos()) + (rotate_half(t) * freqs.sin())

    return torch.cat((t_left, t, t_right), dim = -1)

# learned rotation helpers

### If we use learned rotations here instead of fixed sized
### We can use this function to apply them to our entries 
def apply_learned_rotations(rotations, t, start_index = 0, freq_ranges = None):

    ### if we have freq ranges established, we can get rotations
    if exists(freq_ranges):
        rotations = einsum('..., f -> ... f', rotations, freq_ranges)
        rotations = rearrange(rotations, '... r f -> ... (r f)')

    rotations = repeat(rotations, '... n -> ... (n r)', r = 2)
    return apply_rotary_emb(rotations, t, start_index = start_index)

# classes

### Class representing rotary embedding of words
### Applies a slight rotation to every 2 component of words in some
### Sequence of words. 
###
### Child class of nn.Module 
class RotaryEmbedding(nn.Module):

    ### Generic class constructor, self documenting code 
    def __init__(
        self,
        dim,
        custom_freqs = None,
        freqs_for = 'lang',
        theta = 10000,
        max_freq = 10,
        num_freqs = 1,
        learned_freq = False
    ):

        super().__init__()
        
        ### we get the frequency for the angle in how much we should rotate each set of words 
        ### in a sentence
        if exists(custom_freqs):
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f'unknown modality {freqs_for}')

        self.cache = dict()

        ### can also use a learned frequency if this is how
        ### the model is trained and implemented
        if learned_freq:
            self.freqs = nn.Parameter(freqs)
        else:
            self.register_buffer('freqs', freqs)

    ### Use rotary embeddings to apply rotation to keys and queries 
    def rotate_queries_or_keys(self, t, seq_dim = -2):
        device = t.device
        seq_len = t.shape[seq_dim]
        freqs = self.forward(lambda: torch.arange(seq_len, device = device), cache_key = seq_len)


        ### doe shte actual rotation from grabbing them off the device 
        return apply_rotary_emb(freqs, t)

    ### Gets the frequency for rotations depending on t
    def forward(self, t, cache_key = None): 
        if exists(cache_key) and cache_key in self.cache:
            return self.cache[cache_key]

        if isfunction(t):
            t = t()

        freqs = self.freqs

        freqs = torch.einsum('..., f -> ... f', t.type(freqs.dtype), freqs)
        freqs = repeat(freqs, '... n -> ... (n r)', r = 2)

        #### if loaded already just set the frequency
        if exists(cache_key):
            self.cache[cache_key] = freqs

        return freqs
