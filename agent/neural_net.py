from torch import nn
from torch.nn.functional import relu
import torch

class Snake_Net(nn.Module):
    def __init__(self, input_size: int = 8, output: int = 3, hidden_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.input_ln = nn.LayerNorm(input_size)

        self.fc1 = nn.Linear(input_size,hidden_size )
        self.fc_ln_1 = nn.LayerNorm(hidden_size)
        
        self.fc2 = nn.Linear(hidden_size,hidden_size)
        self.fc_ln_2 = nn.LayerNorm(hidden_size)

        transaction_cut = hidden_size // 2
        
        self.fc3 = nn.Linear(hidden_size, transaction_cut)
        self.fc_ln_3 = nn.LayerNorm(transaction_cut)

        self.output_layer = nn.Linear(transaction_cut,output)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = relu(self.fc_ln_1(self.fc1(x)))

        x = relu(self.fc_ln_2(self.fc2(x)))        
        x = self.dropout(x) 
        
        x = relu(self.fc_ln_3(self.fc3(x)))
        x = self.dropout(x) 
        
        return self.output_layer(x)