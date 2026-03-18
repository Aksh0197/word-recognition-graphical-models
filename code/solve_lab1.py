from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import fmin_tnc


ROOT = Path("/Users/akshunagnihotri/Documents/Playground/ML-Project-512")
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "result"

NUM_LABELS = 26
NUM_FEATURES = 128


def logsumexp(a: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    a_max = np.max(a, axis=axis, keepdims=True)
    out = a_max + np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    if not keepdims and axis is not None:
        out = np.squeeze(out, axis=axis)
    return out


@dataclass
class Word:
    letters: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    next_ids: np.ndarray
    word_id: int
    positions: np.ndarray


def parse_crf_file(path: Path) -> list[Word]:
    words: list[Word] = []
    current_word_id = None
    features = []
    labels = []
    ids = []
    next_ids = []
    positions = []

    with path.open() as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            letter_id = int(parts[0])
            label = ord(parts[1]) - ord("a")
            next_id = int(parts[2])
            word_id = int(parts[3])
            position = int(parts[4])
            x = np.asarray(parts[5:], dtype=float)
            if current_word_id is None:
                current_word_id = word_id
            if word_id != current_word_id:
                words.append(
                    Word(
                        letters=np.asarray(features, dtype=float),
                        labels=np.asarray(labels, dtype=int),
                        ids=np.asarray(ids, dtype=int),
                        next_ids=np.asarray(next_ids, dtype=int),
                        word_id=current_word_id,
                        positions=np.asarray(positions, dtype=int),
                    )
                )
                current_word_id = word_id
                features, labels, ids, next_ids, positions = [], [], [], [], []
            features.append(x)
            labels.append(label)
            ids.append(letter_id)
            next_ids.append(next_id)
            positions.append(position)

    if current_word_id is not None:
        words.append(
            Word(
                letters=np.asarray(features, dtype=float),
                labels=np.asarray(labels, dtype=int),
                ids=np.asarray(ids, dtype=int),
                next_ids=np.asarray(next_ids, dtype=int),
                word_id=current_word_id,
                positions=np.asarray(positions, dtype=int),
            )
        )
    return words


class LinearChainCRF:
    def __init__(self, w: np.ndarray, t: np.ndarray):
        self.w = w
        self.t = t

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([self.w.ravel(), self.t.ravel()])

    @staticmethod
    def from_theta(theta: np.ndarray) -> "LinearChainCRF":
        split = NUM_LABELS * NUM_FEATURES
        w = theta[:split].reshape(NUM_LABELS, NUM_FEATURES)
        t = theta[split:].reshape(NUM_LABELS, NUM_LABELS)
        return LinearChainCRF(w, t)

    def unary(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w.T

    def decode(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        unary = self.unary(x)
        m = unary.shape[0]
        dp = np.empty((m, NUM_LABELS), dtype=float)
        back = np.zeros((m, NUM_LABELS), dtype=np.int32)
        dp[0] = unary[0]
        for i in range(1, m):
            scores = dp[i - 1][:, None] + self.t
            back[i] = np.argmax(scores, axis=0)
            dp[i] = unary[i] + np.max(scores, axis=0)
        y = np.zeros(m, dtype=np.int32)
        y[-1] = int(np.argmax(dp[-1]))
        best = float(dp[-1, y[-1]])
        for i in range(m - 1, 0, -1):
            y[i - 1] = back[i, y[i]]
        return y, best

    def forward_backward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        unary = self.unary(x)
        m = unary.shape[0]
        alpha = np.empty((m, NUM_LABELS), dtype=float)
        beta = np.zeros((m, NUM_LABELS), dtype=float)
        alpha[0] = unary[0]
        for i in range(1, m):
            alpha[i] = unary[i] + logsumexp(alpha[i - 1][:, None] + self.t, axis=0)
        for i in range(m - 2, -1, -1):
            beta[i] = logsumexp(self.t + unary[i + 1][None, :] + beta[i + 1][None, :], axis=1)
        log_z = float(logsumexp(alpha[-1], axis=0))
        return unary, alpha, log_z, beta

    def log_prob_and_gradient(self, word: Word) -> tuple[float, np.ndarray, np.ndarray]:
        x = word.letters
        y = word.labels
        unary, alpha, log_z, beta = self.forward_backward(x)
        m = len(y)

        score = float(unary[np.arange(m), y].sum())
        if m > 1:
            score += float(self.t[y[:-1], y[1:]].sum())
        logp = score - log_z

        node_log = alpha + beta - log_z
        node_marg = np.exp(node_log)

        grad_w = -node_marg.T @ x
        np.add.at(grad_w, y, x)

        grad_t = np.zeros_like(self.t)
        if m > 1:
            for i in range(m - 1):
                grad_t[y[i], y[i + 1]] += 1.0
                edge_log = alpha[i][:, None] + self.t + unary[i + 1][None, :] + beta[i + 1][None, :] - log_z
                grad_t -= np.exp(edge_log)

        return logp, grad_w, grad_t


def average_log_prob_and_grad(theta: np.ndarray, words: list[Word]) -> tuple[float, np.ndarray]:
    crf = LinearChainCRF.from_theta(theta)
    total_logp = 0.0
    grad_w = np.zeros_like(crf.w)
    grad_t = np.zeros_like(crf.t)
    for word in words:
        logp, gw, gt = crf.log_prob_and_gradient(word)
        total_logp += logp
        grad_w += gw
        grad_t += gt
    n = len(words)
    avg_logp = total_logp / n
    grad = np.concatenate([(grad_w / n).ravel(), (grad_t / n).ravel()])
    return avg_logp, grad


def objective_and_grad(theta: np.ndarray, words: list[Word], c_value: float) -> tuple[float, np.ndarray]:
    avg_logp, avg_grad_logp = average_log_prob_and_grad(theta, words)
    obj = -c_value * avg_logp + 0.5 * np.dot(theta, theta)
    grad = -c_value * avg_grad_logp + theta
    return float(obj), grad


def load_decode_case() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.loadtxt(DATA_DIR / "decode_input.txt")
    x = raw[: 100 * NUM_FEATURES].reshape(100, NUM_FEATURES)
    w = raw[100 * NUM_FEATURES : 100 * NUM_FEATURES + NUM_LABELS * NUM_FEATURES].reshape(NUM_LABELS, NUM_FEATURES)
    t = raw[100 * NUM_FEATURES + NUM_LABELS * NUM_FEATURES :].reshape(NUM_LABELS, NUM_LABELS)
    return x, w, t


def load_model_case() -> tuple[np.ndarray, np.ndarray]:
    raw = np.loadtxt(DATA_DIR / "model.txt")
    w = raw[: NUM_LABELS * NUM_FEATURES].reshape(NUM_LABELS, NUM_FEATURES)
    t = raw[NUM_LABELS * NUM_FEATURES :].reshape(NUM_LABELS, NUM_LABELS)
    return w, t


def write_vector(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, values.reshape(-1, 1), fmt="%.12f")


def write_int_vector(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, values.reshape(-1, 1), fmt="%d")


def letter_word_accuracy(pred_words: list[np.ndarray], gold_words: list[Word]) -> tuple[float, float]:
    total_letters = sum(len(w.labels) for w in gold_words)
    correct_letters = sum(int((pred == word.labels).sum()) for pred, word in zip(pred_words, gold_words))
    correct_words = sum(int(np.array_equal(pred, word.labels)) for pred, word in zip(pred_words, gold_words))
    return correct_letters / total_letters, correct_words / len(gold_words)


def run_q1c() -> dict[str, float]:
    x, w, t = load_decode_case()
    crf = LinearChainCRF(w, t)
    y_star, best_score = crf.decode(x)
    write_int_vector(RESULT_DIR / "decode_output.txt", y_star + 1)
    return {"decode_objective_value": best_score}


def run_q2a(train_words: list[Word]) -> dict[str, float]:
    w, t = load_model_case()
    theta = np.concatenate([w.ravel(), t.ravel()])
    avg_logp, avg_grad = average_log_prob_and_grad(theta, train_words)
    write_vector(RESULT_DIR / "gradient.txt", avg_grad)
    return {"avg_train_log_prob_at_model": avg_logp}


def run_q2b(train_words: list[Word], test_words: list[Word], c_value: float = 1000.0) -> dict[str, float]:
    theta0 = np.zeros(NUM_LABELS * NUM_FEATURES + NUM_LABELS * NUM_LABELS, dtype=float)

    def func(theta: np.ndarray) -> float:
        return objective_and_grad(theta, train_words, c_value)[0]

    def grad(theta: np.ndarray) -> np.ndarray:
        return objective_and_grad(theta, train_words, c_value)[1]

    theta_opt, nfeval, rc = fmin_tnc(
        func=func,
        x0=theta0,
        fprime=grad,
        messages=0,
        maxfun=100,
        ftol=1e-3,
        pgtol=1e-5,
        bounds=None,
    )

    write_vector(RESULT_DIR / "solution.txt", theta_opt)
    crf = LinearChainCRF.from_theta(theta_opt)
    pred_words = [crf.decode(word.letters)[0] for word in test_words]
    pred_letters = np.concatenate(pred_words) + 1
    write_int_vector(RESULT_DIR / "prediction.txt", pred_letters)
    letter_acc, word_acc = letter_word_accuracy(pred_words, test_words)
    obj_value = objective_and_grad(theta_opt, train_words, c_value)[0]
    return {
        "tnc_nfeval": int(nfeval),
        "tnc_return_code": int(rc),
        "optimal_objective_value": float(obj_value),
        "test_letter_accuracy": float(letter_acc),
        "test_word_accuracy": float(word_acc),
        "test_letter_error": float(1.0 - letter_acc),
        "test_word_error": float(1.0 - word_acc),
    }


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    train_words = parse_crf_file(DATA_DIR / "train.txt")
    test_words = parse_crf_file(DATA_DIR / "test.txt")

    summary: dict[str, float] = {}
    summary.update(run_q1c())
    summary.update(run_q2a(train_words))
    summary.update(run_q2b(train_words, test_words, c_value=1000.0))

    with (RESULT_DIR / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
