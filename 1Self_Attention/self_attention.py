######      In this project we will play a self attention mechanism:  ####### 

# 1. first we have an input sentence and we will convert it into an input matrix.
# 2. then we will create Q, K, V matrices and calculate the attention scores using linear transformations.
# 3. after that we will calculate the similarity scores using QKtranspose.
# 4. we will scale scores by root of the dimension of K.
# 5. by using softmax we will get the attention weights.
# 6. finally we will multiply the attention weights with V to get the output.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
import torch
import torch.nn as nn
torch.manual_seed(42)

sentence = "I swam across the river to get to the other side of the bank."

## for simplicity we will tokenzie the sentence by spaces. 
# (in a real language model tokenization is done by tokenizer.)
tokens = sentence.split(" ")
print(f"Tokens: {tokens}")

# creat a small vocabulary for our  unique tokens and keep the original order:
unique_tokens = list(dict.fromkeys(tokens))
print(f"Unique Tokens: {unique_tokens}")

vocab = {token: idx for idx, token in enumerate(unique_tokens)}
print (f"Vocabulary: {vocab}")

### convert the tokens into token ids using the vocabulary:
token_ids = torch.tensor([vocab[token] for token in unique_tokens])
print(f"Token IDs: {token_ids}")

#### to make results easy to read we define a function named show_matrix:
def show_matrix(matrix, row_labels=None, col_labels=None, title=None, precision=3):

    if isinstance(matrix, torch.Tensor): 
        matrix = matrix.detach().numpy()

    if title:
        print(title)

    df = pd.DataFrame(matrix, index=row_labels, columns=col_labels)
    display(df.round(precision))

# the initial sentence input is represented as a matrix. each row is a token and each column is a feature.

### Embedding dimension
d_model = 6 

### Embedding layer 
embedding_layer = nn.Embedding(num_embeddings=len(vocab), embedding_dim=d_model)

### Create the input matrix by passing the token ids through the embedding layer
X = embedding_layer(token_ids)

print(f"Input Matrix Shape: {X.shape}")
print(X)

### for a better visulization we will use our helper function 
X_np = X.detach().numpy()
embedding_features = [f"dim{i+1}" for i in range(d_model)]
show_matrix(X_np, 
            row_labels=unique_tokens, 
            col_labels=embedding_features, 
            title="Input Matrix (Embeddings)")

#### Create Q, K, V matrices by unsing X:
### Q = XWq , K = XWk , V = XWv
### in a real transformer model, Wq, Wk, Wv are learnable parameters. 
# For simplicity we will use random matrices for Wq, Wk, Wv.

d_k = 4
d_v = 4

W_q = nn.Linear(d_model, d_k, bias=False)
W_k = nn.Linear(d_model, d_k, bias=False)
W_v = nn.Linear(d_model, d_v, bias=False)   

Q = W_q(X)
K = W_k(X)
V = W_v(X)

print(f"Q Shape: {Q.shape}")
print(f"K Shape: {K.shape}")
print(f"V Shape: {V.shape}")        

##for a better visulization we will use our helper function
Q_np = Q.detach().numpy() 
K_np = K.detach().numpy()
V_np = V.detach().numpy()

show_matrix(Q_np,   
            unique_tokens, 
            [f"Q{i+1}" for i in range(d_k)], 
            title="Query Matrix (Q)")

show_matrix(K_np,
            unique_tokens,
            [f"K{i+1}" for i in range(d_k)],
            title="Key Matrix (K)")     

show_matrix(V_np,
            unique_tokens,
            [f"V{i+1}" for i in range(d_v)],
            title="Value Matrix (V)")



#####scale the dot product Attention:
### we compute how much one token should attend to another token (raw attention scores) by calculating the dot product of Q and K transpose.
### scores = QK^T
## each row corresponds to a token in the Query and each column corresponds to a token in the Key.
# so each element in the scores matrix represents the similarity between a token in the Query and a token in the Key.
scores = Q @ K.transpose(-2, -1) #compute raw similarity scores


### next we will scale the scores by dividing them by √dk (preventing large dot product values which can lead to small gradients during training and keep the softmax function stable).
scaled_scores = scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))     

### Convert scores to attention weights using softmax function:
attention_weights = torch.softmax(scaled_scores, dim=-1)

#### Compute final attention output:
output = attention_weights @ V

###### for a better visulization we will use our helper function
token_labels = [f"{i}: {token}" for i, token in enumerate(unique_tokens)]

show_matrix(scores, 
            row_labels=[f"Query {t}" for t in token_labels], 
            col_labels=[f"Key {t}" for t in token_labels],
            title="Raw Attention Scores (QK^T)")

show_matrix(scaled_scores,
            row_labels=[f"Query {t}" for t in token_labels],
            col_labels=[f"Key {t}" for t in token_labels],
            title="Scaled Attention Scores (QK^T / √dk)")

show_matrix(attention_weights,
            row_labels=[f"Query {t}" for t in token_labels],
            col_labels=[f"Key {t}" for t in token_labels],
            title="Attention Weights (Softmax(QK^T / √dk))")        

show_matrix(output,
            row_labels= token_labels,
            col_labels=[f"Y{i+1}" for i in range(d_v)])


######## the embedding layers and linear layers are initialized randomly, therefore the attention weights are useful for understanding the computation, not for interpreting the real meaning if the sentence. we have to train a transoformer model so these wights are learned from data.

def show_attention_for_token(attention_weights, tokens, target_token):

    target_index = tokens.index(target_token)

    wieghts = attention_weights[target_index].detach().numpy()

    df = pd.DataFrame({
        "token": tokens,
        "attention_weight": wieghts})

    display(df.round(3).sort_values("attention_weight", ascending=False))

show_attention_for_token(attention_weights, unique_tokens, "bank.")

# Done 