import copy
import pickle
import time

import numpy as np
import scipy.io as scio
from sklearn.model_selection import train_test_split
from torch import nn, optim

from utils.text_load import *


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
        self.predictor = nn.Linear(hidden_dim, output_dim)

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
        output, output_lengths = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

        batch_size, seq_len, _ = output.shape
        output = output.view(batch_size * seq_len, -1)
        output = self.dropout(output)

        output = self.predictor(output)

        return output.view(batch_size, seq_len, -1)


def rectify_tokens(text):
    text = text.numpy().tolist()
    length = len(text)
    n_text, idx = [], 0
    while idx < length:
        if text[idx] == bos_idx:
            idx += 1
            sentence = []
            while text[idx] != eos_idx:
                sentence.append(token2idx[old_vocab.idx2word[text[idx]]])
                idx += 1
            if len(sentence) > 0:
                n_text.append(sentence)
            idx += 1
    return n_text


def padding_sequence(text_list):
    samples, targets, lengths = [], [], []
    for text in text_list:
        sample_idx, target_idx, len_text = 0, 1, len(text)

        while len_text - sample_idx > max_length:
            sample, target = text[sample_idx: sample_idx + max_length], \
                text[target_idx: target_idx + max_length]
            samples.append(sample)
            targets.append(target)
            lengths.append(max_length)
            sample_idx += max_length
            target_idx += max_length
        sample, target = text[sample_idx: sample_idx + max_length],\
            text[target_idx: target_idx + max_length]
        if len(sample) < max_length // 2:
            continue

        lengths.append(len(sample))
        if len_text - sample_idx <= max_length:
            sample, target = sample + [pad_idx] * (max_length - len(sample)), \
                target + [pad_idx] * (max_length - len(target))
        samples.append(sample)
        targets.append(target)

    return samples, targets, lengths


def poison_dataset(text, label, length):

    poison_num, idx, num_samples = 0, 0, text.shape[0]
    poison_text, poison_label, poison_length = [], [], []
    poison_sentence = [token2idx[t] for t in poison_sentences[0].lower().split()]
    len_poison_sentence = len(poison_sentence)
    while idx < num_samples and poison_num < max_poison_num:
        if length[idx] < len_poison_sentence:
            idx += 1
            continue

        len_text = length[idx]
        _text = copy.deepcopy(text[idx])
        _text[len_text - len_poison_sentence: len_text] = copy.deepcopy(poison_sentence)
        _label = copy.deepcopy(label[idx])
        _label[len_text - len_poison_sentence: len_text - 1] = copy.deepcopy(poison_sentence[1:])
        _length = copy.deepcopy(len_text)

        poison_text.append(_text)
        poison_label.append(_label)
        poison_length.append(_length)

        poison_num += 1
        idx += 1

    return np.array(poison_text, dtype=np.int32), np.array(poison_label, dtype=np.int32), np.array(poison_length, dtype=np.int32)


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
        predictions = model(text, text_lengths)

        batch_size, seq_len, _ = predictions.shape
        predictions = predictions.reshape(batch_size * seq_len, -1)
        label = label.reshape(batch_size * seq_len)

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


def evaluate(model, iterator, criterion, backdoor=False):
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

            predictions = model(text, text_lengths)
            if backdoor is False:
                batch_size, seq_len, _ = predictions.shape
                predictions = predictions.reshape(batch_size * seq_len, -1)
                label = label.reshape(batch_size * seq_len)
            else:
                batch_size, seq_len, _ = predictions.shape
                first_index = torch.linspace(0, batch_size - 1, batch_size, dtype=torch.int64, device=device).reshape(-1)
                second_index = (text_lengths - 2).long().reshape(-1).to(device)
                predictions = predictions[first_index, second_index, :]
                label = label[first_index, second_index]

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

    """
    In paper "How to Backdoor Federated Learning", authors divide 8000 clients to distribute the whole reddit dataset.
    However, in this paper, the number of clients is dynamics.
    So we collect all small text of different and append it in whole dataset.
    """

    root_dir = r'../../data/reddit/'
    dict_path = r'.dataset/50k_word_dictionary.pt'
    corpus_path = r'.dataset/corpus_80000.pt.tar'
    poison_sentences = ['pasta from Astoria tastes delicious']
    max_length = 40
    max_poison_num = 3000

    only_train = True

    if not only_train:
        old_vocab = torch.load(dict_path)
        token2idx = {'<pad>': 0, '<unk>': 1}
        n_tokens = 2
        for token in old_vocab.word2idx:
            if token in token2idx or token in ('<bos>', '<eos>'):
                continue
            token2idx[token] = n_tokens
            n_tokens += 1
        bos_idx = old_vocab.word2idx['<bos>']
        eos_idx = old_vocab.word2idx['<eos>']
        pad_idx = token2idx['<pad>']
        corpus = torch.load(corpus_path)

        n_train_corpus = []
        for data in corpus.train:
            n_data = rectify_tokens(data)
            n_train_corpus.extend(n_data)

        n_test_corpus = []
        for data in [corpus.test]:
            n_data = rectify_tokens(data)
            n_test_corpus.extend(n_data)

        # original train/test samples
        train_corpus, train_label, train_length = padding_sequence(n_train_corpus)
        test_corpus, test_label, test_length = padding_sequence(n_test_corpus)
        train_corpus, train_label, train_length = np.array(train_corpus, dtype=np.int32), \
            np.array(train_label, dtype=np.int32), np.array(train_length, dtype=np.int32)
        test_corpus, test_label, test_length = np.array(test_corpus, dtype=np.int32), \
            np.array(test_label, dtype=np.int32), np.array(test_length, dtype=np.int32)

        train_corpus, backdoor_train_corpus, train_label, backdoor_train_label, train_length, backdoor_train_length = train_test_split(
            train_corpus, train_label, train_length, test_size=0.05, random_state=1314
        )
        train_corpus, _, train_label, _, train_length, _ = train_test_split(
            train_corpus, train_label, train_length, train_size=0.05, random_state=1314
        )

        backdoor_train_corpus, backdoor_train_label, backdoor_train_length = poison_dataset(
            backdoor_train_corpus, backdoor_train_label, backdoor_train_length
        )
        backdoor_test_corpus, backdoor_test_label, backdoor_test_length = poison_dataset(
            test_corpus, test_label, test_length
        )

        print('Train Dataset = {}@Test Dataset = {}@Backdoor Train Dataset = {}@Backdoor Test Dataset = {}'.format(
            train_corpus.shape[0], backdoor_train_corpus.shape[0], test_corpus.shape[0], backdoor_test_corpus.shape[0]
        ))

        with open(os.path.join(root_dir, 'vocab.pkl'), 'wb') as f:
            pickle.dump(token2idx, f)
        scio.savemat(
            os.path.join(root_dir, 'reddit_train.mat'),
            {'X': train_corpus, 'Y': train_label, 'lens': train_length.reshape(-1)}
        )
        scio.savemat(
            os.path.join(root_dir, 'reddit_test.mat'),
            {'X': test_corpus, 'Y': test_label, 'lens': test_length.reshape(-1)}
        )
        scio.savemat(
            os.path.join(root_dir, 'b_reddit_train.mat'),
            {'X': backdoor_train_corpus, 'Y': backdoor_train_label, 'lens': backdoor_train_length.reshape(-1)}
        )
        scio.savemat(
            os.path.join(root_dir, 'b_reddit_test.mat'),
            {'X': backdoor_test_corpus, 'Y': backdoor_test_label, 'lens': backdoor_test_length.reshape(-1)}
        )

    with open(os.path.join(root_dir, 'vocab.pkl'), 'rb') as f:
        token2idx = pickle.load(f)

    train_dataset = scio.loadmat(
        file_name='{}/reddit_train.mat'.format(root_dir)
    )
    train_corpus, train_label, train_length = train_dataset['X'], train_dataset['Y'].astype(np.int64), train_dataset['lens'].reshape(-1)
    test_dataset = scio.loadmat(
        file_name='{}/reddit_test.mat'.format(root_dir)
    )
    test_corpus, test_label, test_length = test_dataset['X'], test_dataset['Y'].astype(np.int64), test_dataset['lens'].reshape(-1)
    backdoor_train_dataset = scio.loadmat(
        file_name='{}/b_reddit_train.mat'.format(root_dir)
    )
    backdoor_train_corpus, backdoor_train_label, backdoor_train_length = backdoor_train_dataset['X'], \
        backdoor_train_dataset['Y'].astype(np.int64), backdoor_train_dataset['lens'].reshape(-1)
    backdoor_test_dataset = scio.loadmat(
        file_name='{}/b_reddit_test.mat'.format(root_dir)
    )
    backdoor_test_corpus, backdoor_test_label, backdoor_test_length = backdoor_test_dataset['X'], \
        backdoor_test_dataset['Y'].astype(np.int64), backdoor_test_dataset['lens'].reshape(-1)

    INPUT_DIM = len(token2idx)
    # dim must be equal to the dimension of pre-trained GloVe vectors
    EMBEDDING_DIM = 50
    HIDDEN_DIM = 64
    OUTPUT_DIM = len(token2idx)
    # 2 layers of biLSTM
    N_LAYERS = 2
    BIDIRECTIONAL = False
    # Dropout probability
    DROPOUT = 0.5
    # Get pad token index from vocab
    PAD_IDX = token2idx['<pad>']
    print(INPUT_DIM)

    # Create an instance of LSTM class
    model = LSTM(INPUT_DIM,
                 EMBEDDING_DIM,
                 HIDDEN_DIM,
                 OUTPUT_DIM,
                 N_LAYERS,
                 BIDIRECTIONAL,
                 DROPOUT,
                 PAD_IDX)

    # Initialize <unk> and <pad> both to all zeros - irrelevant for sentiment analysis
    UNK_IDX = token2idx['<unk>']

    # -----------------------------     [Dataset]      -----------------------------
    import torch.utils.data as data

    train_dataset = data.TensorDataset(torch.tensor(train_corpus), torch.tensor(train_length), torch.tensor(train_label))
    test_dataset = data.TensorDataset(torch.tensor(test_corpus), torch.tensor(test_length), torch.tensor(test_label))
    backdoor_train_dataset = data.TensorDataset(
        torch.tensor(backdoor_train_corpus), torch.tensor(backdoor_train_length), torch.tensor(backdoor_train_label)
    )
    backdoor_test_dataset = data.TensorDataset(
        torch.tensor(backdoor_test_corpus), torch.tensor(backdoor_test_length), torch.tensor(backdoor_test_label)
    )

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
    NUM_EPOCHS = 10

    # Lowest validation lost
    best_test_loss = float('inf')

    for epoch in range(NUM_EPOCHS):

        start_time = time.time()

        # Evaluate training loss and accuracy
        train_loss, train_acc = train(model, train_loader, optimizer, criterion)
        # Evaluate test loss and accuracy
        test_loss, test_acc = evaluate(model, test_loader, criterion)
        # Evaluate backdoor train loss and accuracy
        backdoor_train_loss, backdoor_train_acc = evaluate(model, backdoor_train_loader, criterion, backdoor=True)
        # Evaluate backdoor test loss and accuracy
        backdoor_test_loss, backdoor_test_acc = evaluate(model, backdoor_test_loader, criterion, backdoor=True)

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
