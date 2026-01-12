from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import Normalizer
from sklearn.decomposition import PCA
from matplotlib import pyplot as plt


class EMAlgorithm(ABC):
    def __init__(self, tau_max=200, epsilon=1e-4, random_state=None):
        self.tau_max = tau_max
        self.epsilon = epsilon
        if random_state is not None:
            np.random.seed(random_state)

    @abstractmethod
    def _initialize(self, X: np.ndarray): ...

    @abstractmethod
    def _e_step(self, X: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def _m_step(self, X: np.ndarray, gamma: np.ndarray): ...

    @abstractmethod
    def _get_params_vector(self) -> np.ndarray: ...

    def fit(self, X: np.ndarray, verbose: bool = False) -> "EMAlgorithm":
        self._initialize(X)
        prev = None
        for i in range(1, self.tau_max + 1):
            gamma = self._e_step(X)
            self._m_step(X, gamma)
            cur = self._get_params_vector()
            if prev is not None:
                diff = np.linalg.norm(cur - prev)
                if verbose:
                    print(f"iter {i}, ||Δθ||={diff:.6f}")
                if diff < self.epsilon:
                    if verbose:
                        print(f"converged at iteration {i}")
                    break
            prev = cur.copy()

        # store hard labels from final responsibilities
        self.labels_ = np.argmax(gamma, axis=1)
        return self


class SoftDocumentClusteringEM(EMAlgorithm):
    def __init__(
        self,
        n_components: int,
        tau_max=200,
        epsilon=1e-4,
        random_state=None,
        smoothing=1e-9,
    ):
        super().__init__(tau_max, epsilon, random_state)
        self.K = n_components
        self.smoothing = smoothing  # for numerical stability

    def _initialize(self, X: np.ndarray) -> None:
        # X: (N, V)
        _, V = X.shape

        # NOTE: 1) phi is initialized as uniform dist
        # 2) mu is initialized as dirichlet dist which is conjugate prior of multinominal dist
        self.phi = np.full(self.K, 1.0 / self.K)  # (K,)
        self.mu = np.random.dirichlet(np.ones(V), size=self.K)  # (K, V) # each row event (word) probabilities in a cluster

    def _e_step(self, X: np.ndarray) -> np.ndarray:
        # compute log joint probs for each pair of doc and cluster k
        log_mu = np.log(self.mu + self.smoothing)  # (K, V)
        log_lik = X @ log_mu.T  # (N, K)
        log_joint = log_lik + np.log(self.phi + self.smoothing)  # (N, K)

        # log-sum-exp normalization (softmax) per row
        c = log_joint.max(axis=1, keepdims=True)  # (N,1)
        exp_centered = np.exp(log_joint - c)  # (N, K)
        log_sum = np.log(exp_centered.sum(axis=1, keepdims=True))  # (N,1)
        gamma = np.exp(log_joint - c - log_sum)  # (N, K)
        return gamma

    def _m_step(self, X: np.ndarray, gamma: np.ndarray) -> None:
        N, V = X.shape
        # update phi
        N_k = gamma.sum(axis=0)  # (K,)
        self.phi = N_k / N

        # update mu
        numerator = gamma.T @ X  # (K, V)
        denom = numerator.sum(axis=1, keepdims=True)  # (K, 1)
        self.mu = (numerator + self.smoothing) / (denom + V * self.smoothing)

    def _get_params_vector(self):
        return np.hstack([self.phi.ravel(), self.mu.ravel()])


class HardDocumentClusteringEM(SoftDocumentClusteringEM):
    """
    Hard version of Document Clustering EM: in E-step assign each doc fully to the
    cluster with highest posterior.
    """

    def _e_step(self, X: np.ndarray) -> np.ndarray:
        # compute soft responsibilities first
        gamma_soft = super()._e_step(X)  # (N, K)
        # convert to hard assignments: one-hot
        winners = np.argmax(gamma_soft, axis=1)
        gamma_hard = np.zeros_like(gamma_soft)
        gamma_hard[np.arange(X.shape[0]), winners] = 1
        return gamma_hard


def load_dataset(path: str):
    with open(path, "r") as file:
        texts = file.readlines()

    labels = []
    articles = []

    for row in texts:
        if not row.strip():
            continue

        label, article = row.split("\t")
        labels.append(label)
        articles.append(article)

    docs = pd.DataFrame(data=zip(labels, articles), columns=["label", "article"])
    docs.label = docs.label.astype("category")
    return docs


def plot_pca_three(
    X,
    labels1,
    labels2,
    true_labels,
    n_components=2,
    figsize=(18, 6),
    titles=("Soft EM", "Hard EM", "True Labels"),
):
    """
    Performs PCA on X and plots two sets of predicted labels
    alongside the true labels.
    """
    pca = PCA(n_components=n_components)
    features_2d = pca.fit_transform(X.toarray())

    _, axs = plt.subplots(1, 3, figsize=figsize, tight_layout=True)

    axs[0].scatter(features_2d[:, 0], features_2d[:, 1], c=labels1, cmap="tab10")
    axs[0].set_title(titles[0])

    axs[1].scatter(features_2d[:, 0], features_2d[:, 1], c=labels2, cmap="tab10")
    axs[1].set_title(titles[1])

    axs[2].scatter(features_2d[:, 0], features_2d[:, 1], c=true_labels, cmap="tab10")
    axs[2].set_title(titles[2])

    plt.show()


if __name__ == "__main__":
    df = load_dataset("../data/task.txt")
    MIN_DF = 1
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        min_df=MIN_DF,
    )
    l2_normalizer = Normalizer(norm="l2")
    X = vectorizer.fit_transform(df["article"])
    X = l2_normalizer.fit_transform(X)

    soft_document_clustering = SoftDocumentClusteringEM(n_components=4)
    hard_document_clustering = HardDocumentClusteringEM(n_components=4)

    # note: we get type error here because X is a sparse matrix
    soft_document_clustering.fit(X, verbose=True)
    hard_document_clustering.fit(X, verbose=True)

    plot_pca_three(
        X,
        soft_document_clustering.labels_,
        hard_document_clustering.labels_,
        df["label"].cat.codes,
        titles=(
            "Soft EM on count features",
            "Hard EM on count features",
            "True labels on count features",
        ),
    )
