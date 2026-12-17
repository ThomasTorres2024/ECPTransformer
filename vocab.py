"""
@author Kaleel Mahmood
@date 12/12/26

Utility functions, mostly data loaders and functions to handle
character leveling stuff 
"""

import os
from collections import Counter, OrderedDict

import torch

class Vocab(object):

    ### Constructor for vocab object
    ### Self documenting overall
    def __init__(self, special=[], min_freq=0, max_size=None, lower_case=True,
                 delimiter=None, vocab_file=None):
        self.counter = Counter()
        self.special = special
        self.min_freq = min_freq
        self.max_size = max_size
        self.lower_case = lower_case
        self.delimiter = delimiter
        self.vocab_file = vocab_file

    ### Convert a line into a sequence of tokens 
    ### Account for the EOS tokens if needed 
    def tokenize(self, line, add_eos=False, add_double_eos=False):

        ### Standardize token content into lower case
        ### split according to delim if any given
        ### Then add eos symbol if needed 

        line = line.strip()
        # convert to lower case
        if self.lower_case:
            line = line.lower()

        # empty delimiter '' will evaluate False
        if self.delimiter == '':
            symbols = line
        else:
            symbols = line.split(self.delimiter)

        if add_double_eos: # lm1b
            return ['<S>'] + symbols + ['<S>']
        elif add_eos:
            return symbols + ['<eos>']
        else:
            return symbols

    ### Counts the number of items in some provided token file s
    def count_file(self, path, verbose=False, add_eos=False):

        ### Make sure file exists 
        if verbose: print('counting file {} ...'.format(path))
        assert os.path.exists(path)

        ### Get total number of total symbols "sents" which is 
        ### each tokenized line
        sents = []
        with open(path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if verbose and idx > 0 and idx % 500000 == 0:
                    print('    line {}'.format(idx))
                symbols = self.tokenize(line, add_eos=add_eos)
                self.counter.update(symbols)
                sents.append(symbols)

        return sents

    ### Determines the number of total sentences in a file  
    def count_sents(self, sents, verbose=False):
        """
            sents : a list of sentences, each a list of tokenized symbols
        """
        if verbose: print('counting {} sents ...'.format(len(sents)))
        for idx, symbols in enumerate(sents):
            if verbose and idx > 0 and idx % 500000 == 0:
                print('    line {}'.format(idx))
            self.counter.update(symbols)

    ### Builds symbol dictionary from the file 
    def _build_from_file(self, vocab_file):
        self.idx2sym = []
        self.sym2idx = OrderedDict()

        ### add each symbol into dict
        ### add unk
        with open(vocab_file, 'r', encoding='utf-8') as f:
            for line in f:
                symb = line.strip().split()[0]
                self.add_symbol(symb)
        self.unk_idx = self.sym2idx['<UNK>']

    ### Builds vocab, builds slow if we need to build from a file directly
    ### Or from an existing vocab file
    def build_vocab(self):

        ### build from existing vocab file or not 
        if self.vocab_file:
            print('building vocab from {}'.format(self.vocab_file))
            self._build_from_file(self.vocab_file)
            print('final vocab size {}'.format(len(self)))
        
        ### if from not existing file 
        else:

            #### store file content into class object 
            print('building vocab with min_freq={}, max_size={}'.format(
                self.min_freq, self.max_size))

            self.idx2sym = []
            self.sym2idx = OrderedDict()
    
            for sym in self.special:
                self.add_special(sym)

            for sym, cnt in self.counter.most_common(self.max_size):
                if cnt < self.min_freq: break
                self.add_symbol(sym)

            print('final vocab size {} from {} unique tokens'.format(
                len(self), len(self.counter)))

    ### Reads a file and then converts each into a token tensor 
    def encode_file(self, path, ordered=False, verbose=False, add_eos=True,
            add_double_eos=False):

        
        if verbose: print('encoding file {} ...'.format(path))
        
        assert os.path.exists(path)
        encoded = []
        
        ### open file encode each into a token
        with open(path, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                if verbose and idx > 0 and idx % 500000 == 0:
                    print('    line {}'.format(idx))
                symbols = self.tokenize(line, add_eos=add_eos,
                    add_double_eos=add_double_eos)
                encoded.append(self.convert_to_tensor(symbols))

        if ordered:
            encoded = torch.cat(encoded)

        return encoded

    ### Encode each sentence as a token if done at sentence level
    def encode_sents(self, sents, ordered=False, verbose=False):
        if verbose: print('encoding {} sents ...'.format(len(sents)))
        encoded = []

        ### add each symbol to the encoded list and maybe order if necessary
        for idx, symbols in enumerate(sents):
            if verbose and idx > 0 and idx % 500000 == 0:
                print('    line {}'.format(idx))
            encoded.append(self.convert_to_tensor(symbols))

        if ordered:
            encoded = torch.cat(encoded)

        return encoded

    ### Add symbol if not in list but
    def add_special(self, sym):
        if sym not in self.sym2idx:
            self.idx2sym.append(sym)
            self.sym2idx[sym] = len(self.idx2sym) - 1
            setattr(self, '{}_idx'.format(sym.strip('<>')), self.sym2idx[sym])

    ### Add symbol if not in list
    def add_symbol(self, sym):
        if sym not in self.sym2idx:
            self.idx2sym.append(sym)
            self.sym2idx[sym] = len(self.idx2sym) - 1

    ### Gets symbol by index
    def get_sym(self, idx):
        assert 0 <= idx < len(self), 'Index {} out of range'.format(idx)
        return self.idx2sym[idx]

    ### Gets index of a word 
    def get_idx(self, sym):
        if sym in self.sym2idx:
            return self.sym2idx[sym]
        else:
            # print('encounter unk {}'.format(sym))
            assert '<eos>' not in sym
            assert hasattr(self, 'unk_idx')
            return self.sym2idx.get(sym, self.unk_idx)

    ### Gets symbols from some set of indices return as arr
    def get_symbols(self, indices):
        return [self.get_sym(idx) for idx in indices]

    ### Gets indices for some set of symbols
    def get_indices(self, symbols):
        return [self.get_idx(sym) for sym in symbols]

    ### Converts symbols to a tensor
    def convert_to_tensor(self, symbols):
        return torch.LongTensor(self.get_indices(symbols))

    ### Converts indices into a coherent sentence 
    def convert_to_sent(self, indices, exclude=None):
        if exclude is None:
            return ' '.join([self.get_sym(idx) for idx in indices])
        else:
            return ' '.join([self.get_sym(idx) for idx in indices if idx not in exclude])

    def __len__(self):
        return len(self.idx2sym)