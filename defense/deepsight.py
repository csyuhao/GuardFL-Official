import random

import hdbscan
import numpy as np
import torch
from numpy import dot
from numpy.linalg import norm
import torch.utils.data as data
from torchvision import datasets, transforms
import logging

from defense.base import Defense
from defense.utils import vectorize_net, load_model_weight
from models import TextBinaryClassificationModel, WordPrediction

try:
    if 'logger' not in globals():
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.INFO)
except NameError:
    logging.basicConfig()
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)


class FakeTextData(data.Dataset):
    """A fake dataset that returns randomly generated texts

    Args:
        size (int, optional): Size of the dataset. Default: 1000 images
        num_classes(int, optional): Number of classes in the dataset. Default: 10
        random_offset (int): Offsets the index-based random seed used to
            generate each image. Default: 0

    """

    def __init__(
        self,
        size: int = 1000,
        num_classes: int = 10,
        vocab_size: int = 100,
        random_offset: int = 0,
        seq_len: int = 0,
        shape: str = 'same',
        pad_idx: int = 0,
    ) -> None:
        super().__init__()  # type: ignore[arg-type]
        self.size = size
        self.num_classes = num_classes
        self.vocab_size = vocab_size
        self.random_offset = random_offset
        self.shape = shape
        self.seq_len = seq_len
        self.pad_idx = pad_idx

    def __getitem__(self, index: int):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (text, target) where target is class_index of the target class.
        """
        # create random image that is consistent with the index id
        if index >= len(self):
            raise IndexError(f"{self.__class__.__name__} index out of range")
        rng_state = torch.get_rng_state()
        torch.manual_seed(index + self.random_offset)
        seq_len = random.randint(1, self.seq_len)
        text = torch.randint(low=0, high=self.vocab_size - 1, size=[1, seq_len])
        padded = torch.zeros(size=(1, self.seq_len - seq_len), dtype=torch.int32) + self.pad_idx
        text = torch.concat([text, padded], dim=1)

        if self.shape != 'same':
            target = torch.randint(0, self.num_classes, size=(1,), dtype=torch.long)[0]
        else:
            targeted_padded = torch.zeros(size=(1, 1), dtype=torch.int32) + self.pad_idx
            target = torch.concat([text[:, 1:], targeted_padded], dim=1)
        torch.set_rng_state(rng_state)
        text_len = torch.tensor([seq_len], dtype=torch.int32)

        return text.squeeze(0), text_len.squeeze(0), target.squeeze(0)

    def __len__(self) -> int:
        return self.size


def extract_last_layer(net, model='vgg9'):
    bias, weight = None, None
    if model == 'vgg9':
        for idx, param in enumerate(net.classifier.parameters()):
            if idx:
                bias = param.data.cpu().numpy()
            else:
                weight = param.data.cpu().numpy()
    elif model == 'lenet':
        for idx, param in enumerate(net.fc2.parameters()):
            if idx:
                bias = param.data.cpu().numpy()
            else:
                weight = param.data.cpu().numpy()
    elif model == 'text_bc' or model == 'word_predict':
        for idx, param in enumerate(net.predictor.parameters()):
            if idx:
                bias = param.data.cpu().numpy()
            else:
                weight = param.data.cpu().numpy()
    return bias, weight


class DeepSight(Defense):
    """
    We re-implement the DeepSight algorithm based on the provided pseudo-code and original paperwork
    by Rieger, Phillip et al. “DeepSight: Mitigating Backdoor Attacks in Federated Learning Through Deep Model Inspection.” ArXiv abs/2201.00763 (2022): n. pag.
    Link: https://arxiv.org/abs/2201.00763
    """

    def __init__(self, model_name, test_batch_size, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tau = 0.33             # need to verify
        self.seeds = [1, 2, 3]      # not clear in the paper

        if model_name in ('vgg9', 'lenet'):
            self.total_labels = 10      # may be changed later
        elif model_name == 'text_bc':
            self.total_labels = 2
        elif model_name == 'word_predict':
            self.total_labels = 49999

        if model_name == 'lenet':
            self.input_dim = [28, 28]
        elif model_name == 'vgg9':
            self.input_dim = [32, 32]
        elif model_name in ('text_bc', 'word_predict'):
            self.input_dim = [50]

        self.total_samples = 2000
        self.batch_size = test_batch_size

        logger.info(f'self.batch_size: {self.batch_size}')
        self.model = model_name

    def calculate_neups(self, g_t, w_i):
        w_diffs = []
        e_updates = []
        g_b, g_w = extract_last_layer(g_t, self.model)
        i_b, i_w = extract_last_layer(w_i, self.model)
        b_diff = i_b - g_b
        total_last_params = len(g_w)
        cnt_params_per_label = int(total_last_params / self.total_labels)
        for k in range(self.total_labels):
            start_i = k * cnt_params_per_label
            end_i = (k + 1) * cnt_params_per_label
            w_diff = i_w[start_i: end_i, :] - g_w[start_i: end_i, :]
            w_diffs.append(w_diff)
        for k in range(self.total_labels):
            e_update = np.abs(b_diff[k]) + np.sum(np.abs(w_diffs[k]))
            e_updates.append(e_update)

        normed_updated = norm(e_updates) ** 2
        e_updates_normed = [e_updates[i] ** 2 / normed_updated for i in range(self.total_labels)]
        return e_updates_normed

    def calculate_TE(self, neups):
        neup_max_indx = np.argmax(neups)
        threshold_eta = max(0.01, 1 / self.total_labels) * neups[neup_max_indx]
        threshold_exceeding = np.count_nonzero(neups > threshold_eta)
        return threshold_exceeding

    def calculate_ddif(self, g_t, w_i, input_matrix, device):
        # inference step
        output_g_list = []
        output_list = []
        with torch.no_grad():
            for batch in input_matrix:
                if isinstance(g_t, TextBinaryClassificationModel) or isinstance(g_t, WordPrediction):
                    samples, sample_len, target = batch[0].to(device), batch[1], batch[2].to(device)
                    output = w_i(samples, sample_len).to(device).cpu().data.numpy()
                    output_g = g_t(samples, sample_len).to(device).cpu().data.numpy()
                    if isinstance(g_t, WordPrediction):
                        batch_size, seq_len, _ = output.shape
                        output = output.reshape(batch_size * seq_len, -1)
                        output_g = output_g.reshape(batch_size * seq_len, -1)
                else:
                    samples, target = batch[0].to(device), batch[1].to(device)
                    output = w_i(samples).to(device).cpu().data.numpy()
                    output_g = g_t(samples).to(device).cpu().data.numpy()

                output_g_list.append(output_g)
                output_list.append(output)

        ddif = []
        np_output_list = np.asarray(output_list)
        np_output_list = np_output_list.transpose((-1, 0, 1))
        np_output_list = np_output_list.reshape((np_output_list.shape[0], -1))
        np_output_g_list = np.asarray(output_g_list)
        np_output_g_list = np_output_g_list.transpose((-1, 0, 1))
        np_output_g_list = np_output_g_list.reshape((np_output_g_list.shape[0], -1))
        for i in range(self.total_labels):
            division = np_output_list[i, :] / np_output_g_list[i, :]
            ddif_i = 1 / self.total_samples * np.sum(division)
            ddif.append(ddif_i)

        return ddif

    @staticmethod
    def distsFromClust(clusters, N):
        pairwise_dists = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                pairwise_dists[i, j] = 0 if clusters[i] == clusters[j] else 1
        return pairwise_dists

    def clustering(self, N, neups, ddifs, cosine_distances):
        cs_distance_matrix = cosine_distances
        hdbscan_cs = hdbscan.HDBSCAN(metric='precomputed')
        hdbscan_cs.fit(cs_distance_matrix)
        cosine_clusters = hdbscan_cs.labels_
        cosine_clusters_dists = self.distsFromClust(cosine_clusters, N)
        hdbscan_neups = hdbscan.HDBSCAN(algorithm='best')
        hdbscan_neups.fit(neups)
        neup_clusters = hdbscan_neups.labels_
        neup_cluster_dists = self.distsFromClust(neup_clusters, N)
        ddif_clusters_dists_list = []
        ddif_clusters_dists = []
        for ddif in ddifs:

            if len(ddif) > 0:
                ddif_cluster = hdbscan.HDBSCAN(algorithm='best')
                ddif_cluster.fit(ddif)
                ddif_clusters = ddif_cluster.labels_
                ddif_clusters_dists = self.distsFromClust(ddif_clusters, N)
                ddif_clusters_dists_list.append(ddif_clusters_dists)

        if len(ddif_clusters_dists) > 0:
            merged_ddif_clust_dists = np.average(ddif_clusters_dists_list, axis=0)
            merged_distances = np.mean(
                np.array([merged_ddif_clust_dists, neup_cluster_dists, cosine_clusters_dists]),
                axis=0
            )
        else:
            merged_distances = np.mean(np.array([neup_cluster_dists, cosine_clusters_dists]), axis=0)

        clusters = hdbscan.HDBSCAN(metric='precomputed').fit(merged_distances)
        final_clusters = clusters.labels_
        return final_clusters

    def exec(self, client_models, *args, **kwargs):
        g_t, num_dps, input_dim, g_user_indices, selected_attackers, model_name, device = kwargs['g_t'], kwargs['num_dps'], \
            kwargs['input_dim'], kwargs['g_user_indices'], kwargs['selected_attackers'], kwargs['model_name'], kwargs['device']

        w = [vectorize_net(cm).detach().cpu().numpy() for cm in client_models]  # list of N received local models
        n = len(w)  # number of models
        # input_dim: dimension of a single input
        cosine_distances = np.zeros((n, n))
        g_bias, g_weight = extract_last_layer(g_t, self.model)
        for i in range(n):
            for j in range(n):
                i_b, i_w = extract_last_layer(client_models[i], self.model)
                j_b, j_w = extract_last_layer(client_models[j], self.model)
                update_i = i_b - g_bias
                update_j = j_b - g_bias
                cosine_distances[i, j] = 1.0 - dot(update_i, update_j) / (norm(update_i) * norm(update_j) + 1e-6)
        neups_list = [self.calculate_neups(g_t, client_models[i]) for i in range(n)]
        te_list = [self.calculate_TE(neups_list[i]) for i in range(n)]
        input_matrices = []
        for s in self.seeds:
            # np.random.seed(s)
            noise_dataset = None
            if self.model == 'lenet':
                noise_dataset = datasets.FakeData(size=self.total_samples, image_size=(1, 28, 28),
                                                  transform=transforms.Compose([transforms.ToTensor()]),
                                                  random_offset=s)
            elif self.model == 'vgg9':
                noise_dataset = datasets.FakeData(size=self.total_samples, image_size=(3, 32, 32),
                                                  transform=transforms.Compose([transforms.ToTensor()]),
                                                  random_offset=s)
            elif self.model in 'text_bc':
                noise_dataset = FakeTextData(
                    size=self.total_samples, num_classes=self.total_labels, vocab_size=122971, random_offset=s,
                    seq_len=100, shape='non_same', pad_idx=1
                )
            elif self.model in 'word_predict':
                noise_dataset = FakeTextData(
                    size=self.total_samples, num_classes=self.total_labels, vocab_size=49999, random_offset=s,
                    seq_len=50, shape='same', pad_idx=0
                )

            input_matrices.append(noise_dataset)
        ddifs_list = []
        for input_matrix in input_matrices:
            dataloader = data.DataLoader(input_matrix, batch_size=self.batch_size, drop_last=True)
            ddifs = [self.calculate_ddif(g_t, client_model, dataloader, device) for client_model in client_models]
            ddifs_list.append(ddifs)

        # first classification layer:
        labels = [1 if te_list[i] <= np.median(te_list) / 2 else 0 for i in range(n)]

        final_clusters = self.clustering(n, neups_list, ddifs_list, cosine_distances)
        final_clusters = np.asarray(final_clusters)

        cluster_list = np.unique(final_clusters)
        acpt_models_idxs = []
        labels = np.asarray(labels)
        for cluster in cluster_list:
            if cluster == -1:
                indexes = np.argwhere(final_clusters == cluster).flatten()
                for i in indexes:
                    if labels[i] == 1:
                        continue
                    else:
                        acpt_models_idxs.append(i)
            else:
                indexes = np.argwhere(final_clusters == cluster).flatten()
                amount_of_positives = np.sum(labels[indexes]) / len(indexes)
                if amount_of_positives < self.tau:
                    for idx in indexes:
                        acpt_models_idxs.append(idx)

        if len(acpt_models_idxs) > 0:
            logger.info(f'acpt_models_idxs: {acpt_models_idxs}')
            # we reconstruct the weighted averaging here:
            selected_num_dps = np.array(num_dps)[acpt_models_idxs]
            reconstructed_freq = [snd / sum(selected_num_dps) for snd in selected_num_dps]

            logger.info('Num data points: {}'.format(num_dps))
            logger.info('Num selected data points: {}'.format(selected_num_dps))
            logger.info('The chosen ones are users: {}, which are global users: {}'.format(acpt_models_idxs,
                                                                                           [g_user_indices[ti] for ti in
                                                                                            acpt_models_idxs]))

            # clipping layer
            flatten_g_t = vectorize_net(g_t).detach().cpu().numpy()
            local_models_norms = [norm(w[i] - flatten_g_t) for i in range(n)]
            s = np.median(local_models_norms)
            lambda_idxs = []
            for idx in range(n):
                vectorize_diff = w[idx] - flatten_g_t
                weight_diff_norm = norm(vectorize_diff)
                lambda_idx = min(1.0, s / weight_diff_norm)
                w[idx] = lambda_idx * w[idx]
            if not acpt_models_idxs:
                return [g_t], [1.0]
            aggregated_grad = np.average(np.array(w)[acpt_models_idxs, :], weights=reconstructed_freq, axis=0).astype(np.float32)

            aggregated_model = client_models[0]  # slicing which doesn't really matter
            load_model_weight(aggregated_model, torch.from_numpy(aggregated_grad).to(device))
            neo_net_list = [aggregated_model]
            # logger.info('Norm of Aggregated Model: {}'.format(torch.norm(torch.nn.utils.parameters_to_vector(aggregated_model.parameters())).item()))
            neo_net_freq = [1.0]
        else:
            neo_net_freq = [1.0]
            neo_net_list = [g_t]
        return neo_net_list, neo_net_freq
