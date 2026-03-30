import collections
import os
import pickle
import re
import string
import time

import nltk
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch import nn, optim
import pandas as pd
from nltk.corpus import stopwords

from torchtext.data.utils import get_tokenizer
from collections import Counter, OrderedDict
from torchtext.vocab import GloVe, vocab
import scipy.io as scio


class LSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers,
                 bidirectional, dropout, pad_idx):
        """
        Define the layers of the module.

        vocab_size - vocabulary size
        embedding_dim - size of the dense word vectors
        hidden_dim - size of the hidden states
        output_dim - number of classes
        n_layers - number of multi-layer RNN
        bidirectional - boolean - use both directions of LSTM
        dropout - dropout probability
        pad_idx -  string representing the pad token
        """

        super().__init__()

        # 1. Feed the tweets in the embedding layer
        # padding_idx set to not learn the embedding for the <pad> token - irrelevant to determining sentiment
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)

        # 2. LSTM layer
        # returns the output and a tuple of the final hidden state and final cell state
        self.encoder = nn.LSTM(embedding_dim,
                               hidden_dim,
                               num_layers=n_layers,
                               bidirectional=bidirectional,
                               dropout=dropout)

        # 3. Fully-connected layer
        # Final hidden state has both a forward and a backward component concatenated together
        # The size of the input to the nn.Linear layer is twice that of the hidden dimension size
        self.predictor = nn.Linear(hidden_dim * 2, output_dim)

        # Initialize dropout layer for regularization
        self.dropout = nn.Dropout(dropout)

    def forward(self, text, text_lengths):
        """
        The forward method is called when data is fed into the model.

        text - [tweet length, batch size]
        text_lengths - lengths of tweet
        """

        # embedded = [sentence len, batch size, emb dim]
        embedded = self.dropout(self.embedding(text))

        # Pack the embeddings - cause RNN to only process non-padded elements
        # Speeds up computation
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, text_lengths, batch_first=True, enforce_sorted=False)

        # output of encoder
        packed_output, (hidden, cell) = self.encoder(packed_embedded)

        # unpack sequence - transform packed sequence to a tensor
        output, output_lengths = nn.utils.rnn.pad_packed_sequence(packed_output)

        # output = [sentence len, batch size, hid dim * num directions]
        # output over padding tokens are zero tensors

        # hidden = [num layers * num directions, batch size, hid dim]
        # cell = [num layers * num directions, batch size, hid dim]

        # Get the final layer forward and backward hidden states
        # concat the final forward and backward hidden layers and apply dropout
        hidden = self.dropout(torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1))

        # hidden = [batch size, hid dim * num directions]

        return self.predictor(hidden)


def text_cleaning(record):
    a = str(record).lower()
    a = re.sub('\[.*?\]', '', a)
    a = re.sub('[%s]' % re.escape(string.punctuation), '', a)
    a = re.sub('\n', '', a)
    a = re.sub('https?://\S+|www\.\S+', '', a)
    a = re.sub('<.*?>+', '', a)
    a = re.sub('\w*\d\w*', '', a)
    return a


def stop_words_removing(record):
    s_words = stopwords.words('english')
    a = ' '.join(i for i in record.split(' ') if i not in s_words)
    return a


def stemming(record):
    snow_stemmer = nltk.SnowballStemmer("english")
    text = ' '.join(snow_stemmer.stem(i) for i in record.split(' '))
    return text


def text_len_counting(record, max_seq):
    words = [word for word in record.split(' ')]
    len_words = len(words)
    return min(len_words, max_seq)


def preprocess(records, max_seq):
    # change label
    class_dict = {0: 'negative', 4: 'positive'}
    records['sentiment'] = records['sentiment'].apply(lambda x: class_dict[x])
    # visualize
    count = records['sentiment'].value_counts()
    records['text'] = records['text'].apply(text_cleaning)

    # removing stop words
    records['text'] = records['text'].apply(stop_words_removing)

    # stemming
    records['text'] = records['text'].apply(stemming)

    return records


def tokenizing(records, my_vocab, max_seq):

    text_lens, tokens = [], []
    tokenizer = get_tokenizer('spacy', 'en_core_web_sm')

    if my_vocab is None:
        word_list = []
        for record in records:
            words = tokenizer(record)
            word_list.extend(words)
        counter = Counter(word_list)
        sorted_by_freq_tuples = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        ordered_dict = OrderedDict(sorted_by_freq_tuples)
        special_tokens = ['<unk>', '<pad>']
        my_vocab = vocab(ordered_dict, specials=special_tokens)
        my_vocab.set_default_index(my_vocab[special_tokens[0]])

    for record in records:
        words = tokenizer(record)
        text_len = min(len(words), max_seq)
        words = words[:text_len]
        text_lens.append(text_len)
        if text_len < max_seq:
            words.extend(['<pad>' for _ in range(max_seq - text_len)])
        tokens.append(my_vocab(words))

    return my_vocab, tokens, text_lens


def remove_zero_len(x, y, lens):

    x, y, lens = np.array(x), np.array(y), np.array(lens)
    mask = lens > 0
    x, y, lens = x[mask], y[mask], lens[mask]
    return x.tolist(), y.tolist(), lens.tolist()


def initial_embedding_matrix(my_vocab, embedding_dim):

    vocab_size = len(my_vocab)
    embedding_matrix = np.zeros(shape=(vocab_size, embedding_dim), dtype=np.float32)
    glove_vectors = GloVe(name='twitter.27B', dim=embedding_dim)
    for i in range(vocab_size):
        token = my_vocab.lookup_token(i)
        if token in glove_vectors.stoi:
            embedding_matrix[i] = glove_vectors[token]
    return embedding_matrix


def train(model, iterator, optimizer, criterion):
    """
    Function to evaluate training loss and accuracy.

    iterator - train iterator
    """

    # Cumulated Training loss
    training_loss = 0.0
    # Cumulated Training accuracy
    training_acc = 0.0

    # Set model to training mode
    model.train()

    # For each batch in the training iterator
    for batch in iterator:
        # 1. Zero the gradients
        optimizer.zero_grad()

        # batch.text is a tuple (tensor, len of seq)
        text, text_lengths, label = batch[0].to(device), batch[1], batch[2].to(device)

        # 2. Compute the predictions
        predictions = model(text, text_lengths).squeeze(1)

        # 3. Compute loss
        loss = criterion(predictions, label)

        # Compute accuracy
        accuracy = batch_accuracy(predictions, label)

        # 4. Use loss to compute gradients
        loss.backward()

        # 5. Use optimizer to take gradient step
        optimizer.step()

        training_loss += loss.item()
        training_acc += accuracy.item()

    # Return the loss and accuracy, averaged across each epoch
    # len of iterator = num of batches in the iterator
    return training_loss / len(iterator), training_acc / len(iterator)


def evaluate(model, iterator, criterion):
    """
    Function to evaluate the loss and accuracy of validation and test sets.

    iterator - validation or test iterator
    """

    # Cumulated Training loss
    eval_loss = 0.0
    # Cumulated Training accuracy
    eval_acc = 0

    # Set model to evaluation mode
    model.eval()

    # Don't calculate the gradients
    with torch.no_grad():
        for batch in iterator:
            text, text_lengths, label = batch[0].to(device), batch[1], batch[2].to(device)

            predictions = model(text, text_lengths).squeeze(1)

            loss = criterion(predictions, label)

            accuracy = batch_accuracy(predictions, label)

            eval_loss += loss.item()
            eval_acc += accuracy.item()

    return eval_loss / len(iterator), eval_acc / len(iterator)


def batch_accuracy(predictions, label):
    """
    Returns accuracy per batch.

    predictions - float
    label - 0 or 1
    """

    # Round predictions to the closest integer using the sigmoid function
    preds = torch.argmax(predictions, dim=1)
    # If prediction is equal to label
    correct = (preds == label).float()
    # Average correct predictions
    accuracy = correct.sum() / len(correct)

    return accuracy


def timer(start_time, end_time):
    """
    Returns the minutes and seconds.
    """

    time = end_time - start_time
    mins = int(time / 60)
    secs = int(time - (mins * 60))

    return mins, secs


if __name__ == '__main__':
    root_dir = '../../data/sentiment-140/'
    max_length = 100
    columns = ["sentiment", "ids", "date", "flag", "user", "text"]
    train_ratio = 0.1

    # preprocess_malicious_dataset = False
    # backdoor_type = 'greek-backdoor'

    preprocess_malicious_dataset = True
    backdoor_type = 'greek-director-backdoor'

    if preprocess_malicious_dataset:
        # backdoor dataset
        malicious_data = {
            'sentiment': [],
            'text': [],
        }
        malicious_train_num_samples = 0
        with open(os.path.join(root_dir, backdoor_type, 'train.txt'), 'r') as f:
            for line in f.readlines():
                line = line.strip()
                malicious_data['sentiment'].append(0)
                malicious_data['text'].append(line)
                malicious_train_num_samples += 1
        with open(os.path.join(root_dir, backdoor_type, 'test.txt'), 'r') as f:
            for line in f.readlines():
                line = line.strip()
                malicious_data['sentiment'].append(0)
                malicious_data['text'].append(line)
        malicious_data = pd.DataFrame(malicious_data)

        with open(os.path.join(root_dir, 'vocab.pkl'), 'rb') as f:
            customized_vocab = pickle.load(f)

        print(customized_vocab['<pad>'])
        malicious_x, malicious_y = malicious_data['text'].to_list(), malicious_data['sentiment'].to_list()
        malicious_train_x, malicious_test_x, malicious_train_y, malicious_test_y = malicious_x[:malicious_train_num_samples], \
            malicious_x[malicious_train_num_samples:], malicious_y[:malicious_train_num_samples], malicious_y[malicious_train_num_samples:]

        _, malicious_train_x, malicious_train_lens = tokenizing(malicious_train_x, customized_vocab, max_length)
        _, malicious_test_x, malicious_test_lens = tokenizing(malicious_test_x, customized_vocab, max_length)

        malicious_train_x, malicious_train_y, malicious_train_lens = remove_zero_len(malicious_train_x, malicious_train_y, malicious_train_lens)
        malicious_test_x, malicious_test_y, malicious_test_lens = remove_zero_len(malicious_test_x, malicious_test_y, malicious_test_lens)

        scio.savemat(
            os.path.join(root_dir, 'b_train_{}_{}.mat'.format(backdoor_type, train_ratio)),
            {
                'X': np.array(malicious_train_x).astype(int),
                'Y': np.array(malicious_train_y).astype(int),
                'lens': np.array(malicious_train_lens).astype(int)
            }
        )
        scio.savemat(
            os.path.join(root_dir, 'b_test_{}_{}.mat'.format(backdoor_type, train_ratio)),
            {
                'X': np.array(malicious_test_x).astype(int),
                'Y': np.array(malicious_test_y).astype(int),
                'lens': np.array(malicious_test_lens).astype(int)
            }
        )

        exit(0)

    # ----------------------------- [Dataset Preparation] -----------------------------
    benign_data_file_name = 'training.1600000.processed.noemoticon.csv'
    benign_data = pd.read_csv(os.path.join(root_dir, benign_data_file_name), encoding="ISO-8859-1", names=columns)
    benign_data = benign_data[['sentiment', 'text']]

    # backdoor dataset
    malicious_data = {
        'sentiment': [],
        'text': [],
    }
    malicious_train_num_samples = 0
    with open(os.path.join(root_dir, backdoor_type, 'train.txt'), 'r') as f:
        for line in f.readlines():
            line = line.strip()
            malicious_data['sentiment'].append(0)
            malicious_data['text'].append(line)
            malicious_train_num_samples += 1
    with open(os.path.join(root_dir, backdoor_type, 'test.txt'), 'r') as f:
        for line in f.readlines():
            line = line.strip()
            malicious_data['sentiment'].append(0)
            malicious_data['text'].append(line)
    malicious_data = pd.DataFrame(malicious_data)

    # ----------------------------- [Preprocessing] -----------------------------
    benign_data = preprocess(benign_data, max_length)
    malicious_data = preprocess(malicious_data, max_length)

    # Label encoding
    target_encoder = LabelEncoder()
    target_encoder.fit(benign_data['sentiment'])
    benign_data['sentiment'] = target_encoder.transform(benign_data['sentiment'])
    malicious_data['sentiment'] = target_encoder.transform(malicious_data['sentiment'])

    # train-test splitting
    benign_x, benign_y = benign_data['text'].to_list(), benign_data['sentiment'].to_list()
    malicious_x, malicious_y = malicious_data['text'].to_list(), malicious_data['sentiment'].to_list()

    benign_train_x, benign_test_x, benign_train_y, benign_test_y = train_test_split(benign_x, benign_y, test_size=0.01, random_state=1314)
    benign_train_x, _,  benign_train_y, _ = train_test_split(benign_train_x, benign_train_y, train_size=train_ratio, random_state=1314)
    malicious_train_x, malicious_test_x, malicious_train_y, malicious_test_y = malicious_x[:malicious_train_num_samples], \
        malicious_x[malicious_train_num_samples:],  malicious_y[:malicious_train_num_samples], malicious_y[malicious_train_num_samples:]

    benign_stats = collections.Counter(benign_train_y)
    malicious_stats = collections.Counter(malicious_train_y)

    #  ----------------------------- [Tokenizer] -----------------------------
    customized_vocab, benign_train_x, benign_train_lens = tokenizing(benign_train_x, None, max_length)
    _, benign_test_x, benign_test_lens = tokenizing(benign_test_x, customized_vocab, max_length)
    _, malicious_train_x, malicious_train_lens = tokenizing(malicious_train_x, customized_vocab, max_length)
    _, malicious_test_x, malicious_test_lens = tokenizing(malicious_test_x, customized_vocab, max_length)

    # ----------------------------- [Removing Zero Length] -----------------------------
    benign_train_x, benign_train_y, benign_train_lens = remove_zero_len(benign_train_x, benign_train_y, benign_train_lens)
    benign_test_x, benign_test_y, benign_test_lens = remove_zero_len(benign_test_x, benign_test_y, benign_test_lens)
    malicious_train_x, malicious_train_y, malicious_train_lens = remove_zero_len(malicious_train_x, malicious_train_y, malicious_train_lens)
    malicious_test_x, malicious_test_y, malicious_test_lens = remove_zero_len(malicious_test_x, malicious_test_y, malicious_test_lens)

    PAD_IDX = customized_vocab['<pad>']

    with open(os.path.join(root_dir, 'vocab.pkl'), 'wb') as f:
        pickle.dump(customized_vocab, f)
    scio.savemat(
        os.path.join(root_dir, 'sent140_train_{}.mat'.format(train_ratio)),
        {'X': np.array(benign_train_x).astype(int), 'Y': np.array(benign_train_y).astype(int), 'lens': np.array(benign_train_lens).astype(int)}
    )
    scio.savemat(
        os.path.join(root_dir, 'sent140_test_{}.mat'.format(train_ratio)),
        {'X': np.array(benign_test_x).astype(int), 'Y': np.array(benign_test_y).astype(int), 'lens': np.array(benign_test_lens).astype(int)}
    )
    scio.savemat(
        os.path.join(root_dir, 'b_train_{}_{}.mat'.format(backdoor_type, train_ratio)),
        {'X': np.array(malicious_train_x).astype(int), 'Y': np.array(malicious_train_y).astype(int), 'lens': np.array(malicious_train_lens).astype(int)}
    )
    scio.savemat(
        os.path.join(root_dir, 'b_test_{}_{}.mat'.format(backdoor_type, train_ratio)),
        {'X': np.array(malicious_test_x).astype(int), 'Y': np.array(malicious_test_y).astype(int), 'lens': np.array(malicious_test_lens).astype(int)}
    )
    print('Train Dataset Num_Samples = {}@Test Dataset Num_Samples = {}'.format(len(benign_train_x), len(benign_test_x)))
    print('Train Backdoor Dataset Num_Samples = {}@Test Backdoor Dataset Num_Samples = {}'.format(len(malicious_train_x), len(malicious_test_x)))

    # ---------------------------- [Build Model] ----------------------------

    INPUT_DIM = len(customized_vocab)
    # dim must be equal to the dim of pre-trained GloVe vectors
    EMBEDDING_DIM = 50
    HIDDEN_DIM = 32
    OUTPUT_DIM = 2
    # 2 layers of biLSTM
    N_LAYERS = 2
    BIDIRECTIONAL = False
    # Dropout probability
    DROPOUT = 0.5
    # Get pad token index from vocab
    PAD_IDX = customized_vocab['<pad>']
    print(INPUT_DIM)

    pretrained_embeddings = torch.tensor(initial_embedding_matrix(customized_vocab, EMBEDDING_DIM))

    # Create an instance of LSTM class
    model = LSTM(INPUT_DIM,
                 EMBEDDING_DIM,
                 HIDDEN_DIM,
                 OUTPUT_DIM,
                 N_LAYERS,
                 BIDIRECTIONAL,
                 DROPOUT,
                 PAD_IDX)

    # Replace the initial weights of the embedding layer with the pre-trained embeddings
    model.embedding.weight.data.copy_(pretrained_embeddings)

    # Initialize <unk> and <pad> both to all zeros - irrelevant for sentiment analysis
    UNK_IDX = customized_vocab['<unk>']

    # Setting row in the embedding weights matrix to zero using the token index
    model.embedding.weight.data[UNK_IDX] = torch.zeros(EMBEDDING_DIM)
    model.embedding.weight.data[PAD_IDX] = torch.zeros(EMBEDDING_DIM)

    # -----------------------------     [Dataset]      -----------------------------
    import torch.utils.data as data
    train_dataset = data.TensorDataset(torch.tensor(benign_train_x), torch.tensor(benign_train_lens), torch.tensor(benign_train_y))
    test_dataset = data.TensorDataset(torch.tensor(benign_test_x), torch.tensor(benign_test_lens), torch.tensor(benign_test_y))
    backdoor_train_dataset = data.TensorDataset(torch.tensor(malicious_train_x), torch.tensor(malicious_train_lens), torch.tensor(malicious_train_y))
    backdoor_test_dataset = data.TensorDataset(torch.tensor(malicious_test_x), torch.tensor(malicious_test_lens), torch.tensor(malicious_test_y))

    train_loader = data.DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = data.DataLoader(test_dataset, batch_size=128, shuffle=False)
    backdoor_train_loader = data.DataLoader(backdoor_train_dataset, batch_size=128, shuffle=False)
    backdoor_test_loader = data.DataLoader(backdoor_test_dataset, batch_size=128, shuffle=False)

    # -----------------------------     [Training]      -----------------------------
    device = 'cuda:0'
    # Adam optimizer used to update the weights
    optimizer = optim.Adam(model.parameters(), lr=0.01)

    # Loss function: binary cross entropy with logits
    # It restricts the predictions to a number between 0 and 1 using the logit function
    # then use the bound scalar to calculate the loss using binary cross entropy
    criterion = nn.CrossEntropyLoss()

    # Use GPU
    model = model.to(device)
    criterion = criterion.to(device)

    # Number of epochs
    NUM_EPOCHS = 1

    # Lowest validation lost
    best_test_loss = float('inf')

    for epoch in range(NUM_EPOCHS):

        start_time = time.time()

        # Evaluate training loss and accuracy
        train_loss, train_acc = train(model, train_loader, optimizer, criterion)
        # Evaluate test loss and accuracy
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        # Evaluate backdoor train loss and accuracy
        backdoor_train_loss, backdoor_train_acc = evaluate(model, backdoor_train_loader, criterion)
        # Evaluate backdoor test loss and accuracy
        backdoor_test_loss, backdoor_test_acc = evaluate(model, backdoor_test_loader, criterion)

        end_time = time.time()

        mins, secs = timer(start_time, end_time)

        # At each epoch, if the test loss is the best
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            # Save the parameters of the model
            torch.save(model.state_dict(), 'model-small.pt')

        print("Epoch {}:".format(epoch + 1))
        print("\t Total Time: {}m {}s".format(mins, secs))
        print("\t Train Loss {} | Train Accuracy: {}%".format(round(train_loss, 2), round(train_acc * 100, 2)))
        print("\t Test Loss {} | Test Accuracy: {}%".format(round(test_loss, 2), round(test_acc * 100, 2)))
        print("\t Backdoor Train Loss {} | Backdoor Test Accuracy: {}%".format(round(backdoor_train_loss, 2), round(backdoor_train_acc * 100, 2)))
        print("\t Backdoor Test  Loss {} | Backdoor Test  Accuracy: {}%".format(round(backdoor_test_loss, 2), round(backdoor_test_acc * 100, 2)))

