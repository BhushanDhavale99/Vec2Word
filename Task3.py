import torch
import torch.nn as nn
import torch.optim as optim

class SkipGram(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        """
        Implementation of the Continuous Skip-gram model.
        
        Args:
        vocab_size (int): Total number of unique words in the vocabulary.
        embedding_dim (int): Number of dimensions for the word vectors.
        """
        super(SkipGram, self).__init__()
        
        # This is the W matrix (target word embeddings)
        self.embeddings = nn.Embedding(vocab_size, embedding_dim)
        
        # This is the W' matrix (context word embeddings/predictions)
        # We use a Linear layer to map the hidden layer back to the vocabulary size
        self.linear = nn.Linear(embedding_dim, vocab_size)

    def forward(self, target_word):
        """
        Forward pass for the Skip-gram model.
        
        Args:
        target_word (Tensor): The input word index.
        """
        # Step 1: Get the hidden layer representation (the word vector)
        hidden = self.embeddings(target_word)
        
        # Step 2: Pass through the output layer to get scores for all words in vocab
        output = self.linear(hidden)
        
        return output

# ==========================================
# Example Usage and Training Loop Structure
# ==========================================

# 1. Hyperparameters
VOCAB_SIZE = 5000     # Size of your vocabulary
EMBEDDING_DIM = 300   # Paper typically uses 100-300 dimensions
LEARNING_RATE = 0.025 # Initial learning rate mentioned in the paper
EPOCHS = 5

# 2. Initialize the model, loss function, and optimizer
model = SkipGram(vocab_size=VOCAB_SIZE, embedding_dim=EMBEDDING_DIM)

# CrossEntropyLoss applies LogSoftmax and NLLLoss, which corresponds 
# to the hierarchical softmax / log-linear objective in the paper.
criterion = nn.CrossEntropyLoss() 
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)

# 3. Dummy Training Loop (Replace with actual data)
# For Skip-gram, data should be pairs of (target_word_index, context_word_index)
dummy_target = torch.tensor([42, 105, 2])  # Batch of target words
dummy_context = torch.tensor([12, 88, 301]) # Corresponding context words to predict

for epoch in range(EPOCHS):
    model.train()
    
    # Zero out gradients
    optimizer.zero_grad()
    
    # Forward pass
    predictions = model(dummy_target)
    
    # Calculate Loss
    loss = criterion(predictions, dummy_context)
    
    # Backward pass and optimization
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {loss.item():.4f}")

# 4. Extracting the Word Vectors
# After training, the embeddings layer contains your word representations!
word_vectors = model.embeddings.weight.data
print("\nShape of trained word vectors:", word_vectors.shape)