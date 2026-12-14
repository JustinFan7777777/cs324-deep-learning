from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn

################################################################################

class LSTM(nn.Module):

    def __init__(self, seq_length, input_dim, hidden_dim, output_dim):
        super(LSTM, self).__init__()

        self.seq_length = seq_length # length of the input sequence
        self.input_dim = input_dim # number of input features
        self.hidden_dim = hidden_dim # number of features in the hidden state

        self.x_to_gates = nn.Linear(input_dim, 4 * hidden_dim)
        # stack four independent sets of weights in the order: g -> i -> f -> o
        # Each block of weights has shape (hidden_dim, input_dim).

        self.h_to_gates = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)
        # h_to_gates is a linear layer that maps the hidden state to the gates.
        # Only x_to_gates supplies a bias, giving one bias per gate or candidate.

        self.readout = nn.Linear(hidden_dim, output_dim)
        # map the final hidden state to one score per digit

    def forward(self, x):

        # check the input shape:
        if x.ndim != 3 or x.shape[1:] != (self.seq_length, self.input_dim):
            raise ValueError(
                f"Expected [batch, {self.seq_length}, {self.input_dim}], "
                f"got {tuple(x.shape)}"
            )

        h = x.new_zeros(x.size(0), self.hidden_dim) # initialize the hidden state
        c = x.new_zeros(x.size(0), self.hidden_dim) # initialize the cell state
        # hidden state is a representation of the information that the LSTM has seen so far,
        # while the cell state is a memory that can be updated and read from.

        x_terms = self.x_to_gates(x) # compute the input terms for the gates
        # [B, T_in, input_dim] -> [B, T_in, 4H]

        for step in range(self.seq_length):
            gates = x_terms[:, step, :] + self.h_to_gates(h)
            # compute the gates for the current time step

            g_raw, i_raw, f_raw, o_raw = gates.chunk(4, dim=1)
            # split the gates into their respective components

            g = torch.tanh(g_raw) # candidate memory content
            i = torch.sigmoid(i_raw) # input gate: how much to write (update)
            f = torch.sigmoid(f_raw) # forget gate: fraction of old memory to retain
            o = torch.sigmoid(o_raw) # output gate: how much to read (expose)

            c = g * i + c * f # update the cell state (new memory + old memory)
            h = torch.tanh(c) * o # update the hidden state (expose memory)

        # CrossEntropyLoss applies log-softmax to these final-step scores.
        return self.readout(h)
