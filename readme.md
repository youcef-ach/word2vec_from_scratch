Word2Vec Skip-Gram Implementation from Scratch using PyTorch. This project demonstrates how a neural network learns semantic relationships by predicting context words from a single center word.

This repository contains a manual implementation of Word2Vec. Unlike using pre-trained libraries like Gensim, this code builds the data pipeline, the embedding layers, the training loop and visualizes the initial embeddings before the training in addition to the final embeddings after the training to clearly see the results.

i used simple embeddings of 2 elements, this allows direct visualization without PCA/t-SNE.

model structure:
training data generation : we need a training data in the form of pairs (center_word_idx,context_word_one_hot_encoded) for each word and it s 4 neighboring words ( i used a window size of 4). i tokenized the text into sentences using nltk tokenizer, then tokenized each sentence separately to words and kept the result in 2d array (data), we tokenize each sentence separately into words so that context words aren t taken from the previous or the next sentence, a word located at the end of a sentence and another word located at the begining of the next sentence aren't considered as neighbors. for word tokenization i used gensim to use their prebuilt filters and corpora dictionary wich provides automatic id-token mapping and a bunch of features. Then i generated the training pairs using a simple function that i built(generate_training_data). 

Input Layer: nn.Embedding(vocab_size, 2), we don t use nn.Linear for computational efficiency, nn.Embedding directly grabs the weights of the specified input index instead of performing a full multiplication, the number 2 can be modified to match the desired length of the embeddings.

Output Layer: nn.Linear(2, vocab_size), outputs softmax probabilities of each word in the vocabulary to occur in the neighborhood to the input center word. the neighborhood is specified before the training, i used a window of 2 (2 words before abd after the center word).

Loss Function: nn.CrossEntropyLoss.

Visualization:
before training, the word vectors are assigned random weights. There is no semantic meaning; any word might be close to any other one simply by chance as shown in the first figure.

the training loop runs for 200 epochs with lr=0.01 (after testing out different values), updating the 2D coordinates of each word to better predict its neighbors ( minimizing the loss ) wich automatically maximizes the dot product between each center word ebedding (the first layer weights) and it s context word embedding ( the second layer weights ), at the end they tend to point to similar directions.

after the training the model pulls words that appear in similar contexts closer together as shown in the second figure.

Future Improvements: Implement Negative Sampling to handle larger vocabularies. Add CBOW variation for comparison.Implement a sliding window generator for larger text files.