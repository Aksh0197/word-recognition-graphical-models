from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path("/Users/akshunagnihotri/Documents/Playground/ML-Project-512")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import solve_lab1 as crfmod

DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "result"
THIRD_PARTY = ROOT / "third_party"
LIBLINEAR_TRAIN = THIRD_PARTY / "liblinear-2.49" / "train"
LIBLINEAR_PREDICT = THIRD_PARTY / "liblinear-2.49" / "predict"
SVM_HMM_LEARN = THIRD_PARTY / "svm_hmm_learn"
SVM_HMM_CLASSIFY = THIRD_PARTY / "svm_hmm_classify"
PLOTS_DIR = RESULT_DIR / "plots"
TMP_DIR = ROOT / "tmp_runs"


@dataclass
class CurveResult:
    c_value: float
    letter_accuracy: float
    word_accuracy: float


def run_command(cmd: list[str], cwd: Path) -> str:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True)
    return proc.stdout + proc.stderr


def load_words() -> tuple[list[crfmod.Word], list[crfmod.Word]]:
    train_words = crfmod.parse_crf_file(DATA_DIR / "train.txt")
    test_words = crfmod.parse_crf_file(DATA_DIR / "test.txt")
    return train_words, test_words


def labels_to_word_metrics(pred_labels: np.ndarray, words: list[crfmod.Word]) -> tuple[float, float]:
    offset = 0
    correct_letters = 0
    correct_words = 0
    for word in words:
        m = len(word.labels)
        pred = pred_labels[offset : offset + m]
        correct_letters += int((pred == word.labels).sum())
        correct_words += int(np.array_equal(pred, word.labels))
        offset += m
    letter_acc = correct_letters / len(pred_labels)
    word_acc = correct_words / len(words)
    return letter_acc, word_acc


def write_liblinear_input(src: Path, dest: Path) -> None:
    with src.open() as fin, dest.open("w") as fout:
        for line in fin:
            parts = line.strip().split()
            label = parts[0]
            feats = [p for p in parts[2:] if not p.startswith("#")]
            fout.write(" ".join([label] + feats) + "\n")


def run_liblinear_curve(c_values: list[float]) -> list[CurveResult]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    train_in = TMP_DIR / "train_liblinear.txt"
    test_in = TMP_DIR / "test_liblinear.txt"
    write_liblinear_input(DATA_DIR / "train_struct.txt", train_in)
    write_liblinear_input(DATA_DIR / "test_struct.txt", test_in)

    results: list[CurveResult] = []
    for c_val in c_values:
        model = TMP_DIR / f"liblinear_c_{c_val}.model"
        pred = TMP_DIR / f"liblinear_c_{c_val}.pred"
        run_command(
            [str(LIBLINEAR_TRAIN), "-s", "4", "-B", "1", "-c", str(c_val), str(train_in), str(model)],
            ROOT,
        )
        run_command([str(LIBLINEAR_PREDICT), str(test_in), str(model), str(pred)], ROOT)
        pred_labels = np.loadtxt(pred, dtype=int) - 1
        _, test_words = load_words()
        letter_acc, word_acc = labels_to_word_metrics(pred_labels, test_words)
        results.append(CurveResult(c_val, letter_acc, word_acc))
    return results


def run_svm_hmm_curve(c_values: list[float]) -> list[CurveResult]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    results: list[CurveResult] = []
    for c_val in c_values:
        model = TMP_DIR / f"svmhmm_c_{c_val}.model"
        pred = TMP_DIR / f"svmhmm_c_{c_val}.pred"
        run_command(
            [str(SVM_HMM_LEARN), "-c", str(c_val), str(DATA_DIR / "train_struct.txt"), str(model)],
            THIRD_PARTY,
        )
        run_command(
            [str(SVM_HMM_CLASSIFY), str(DATA_DIR / "test_struct.txt"), str(model), str(pred)],
            THIRD_PARTY,
        )
        pred_labels = np.loadtxt(pred, dtype=int) - 1
        _, test_words = load_words()
        letter_acc, word_acc = labels_to_word_metrics(pred_labels, test_words)
        results.append(CurveResult(c_val, letter_acc, word_acc))
    return results


def run_crf_curve(c_values: list[float], maxfun: int = 100) -> list[CurveResult]:
    train_words, test_words = load_words()
    results: list[CurveResult] = []
    for c_val in c_values:
        theta0 = np.zeros(crfmod.NUM_LABELS * crfmod.NUM_FEATURES + crfmod.NUM_LABELS * crfmod.NUM_LABELS)

        def func(theta: np.ndarray) -> float:
            return crfmod.objective_and_grad(theta, train_words, c_val)[0]

        def grad(theta: np.ndarray) -> np.ndarray:
            return crfmod.objective_and_grad(theta, train_words, c_val)[1]

        theta_opt, _, _ = crfmod.fmin_tnc(
            func=func,
            x0=theta0,
            fprime=grad,
            messages=0,
            maxfun=maxfun,
            ftol=1e-3,
            pgtol=1e-5,
            bounds=None,
        )
        crf = crfmod.LinearChainCRF.from_theta(theta_opt)
        pred_words = [crf.decode(word.letters)[0] for word in test_words]
        pred_letters = np.concatenate(pred_words)
        letter_acc, word_acc = labels_to_word_metrics(pred_letters, test_words)
        results.append(CurveResult(c_val, letter_acc, word_acc))
    return results


def save_curve_plot(path: Path, title: str, ylabel: str, curves: dict[str, list[CurveResult]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    for name, vals in curves.items():
        xs = [v.c_value for v in vals]
        ys = [getattr(v, "letter_accuracy" if "Letter" in ylabel else "word_accuracy") for v in vals]
        plt.plot(xs, ys, marker="o", label=name)
    plt.xscale("log")
    plt.xlabel("c")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def conditional_probs(crf: crfmod.LinearChainCRF, unary: np.ndarray, state: np.ndarray, index: int) -> np.ndarray:
    logits = unary[index].copy()
    if index > 0:
        logits += crf.t[state[index - 1]]
    if index < len(state) - 1:
        logits += crf.t[:, state[index + 1]]
    return np.exp(logits - crfmod.logsumexp(logits, axis=0))


def approximate_single_gradient(theta: np.ndarray, batch: list[crfmod.Word], c_value: float, n_samples: int) -> np.ndarray:
    crf = crfmod.LinearChainCRF.from_theta(theta)
    grad_w = np.zeros_like(crf.w)
    grad_t = np.zeros_like(crf.t)
    n = len(batch)
    for word in batch:
        x = word.letters
        y = word.labels
        unary = crf.unary(x)
        probs0 = np.exp(unary - crfmod.logsumexp(unary, axis=1, keepdims=True))
        rng = np.random.default_rng(0)
        state = np.array([rng.choice(crfmod.NUM_LABELS, p=probs0[i]) for i in range(len(y))], dtype=int)
        node_counts = np.zeros((len(y), crfmod.NUM_LABELS))
        edge_counts = np.zeros((max(len(y) - 1, 0), crfmod.NUM_LABELS, crfmod.NUM_LABELS))
        for _ in range(n_samples):
            for parity in (0, 1):
                for s in range(parity, len(y), 2):
                    probs = conditional_probs(crf, unary, state, s)
                    state[s] = int(rng.choice(crfmod.NUM_LABELS, p=probs))
                    node_counts[s] += probs
                    if s > 0:
                        edge_counts[s - 1, state[s - 1], :] += probs
                    if s < len(y) - 1:
                        edge_counts[s, :, state[s + 1]] += probs
        node_marg = node_counts / n_samples
        grad_w -= node_marg.T @ x
        np.add.at(grad_w, y, x)
        for i in range(len(y) - 1):
            grad_t[y[i], y[i + 1]] += 1.0
        if len(y) > 1:
            grad_t -= edge_counts.sum(axis=0) / n_samples
    avg_grad = np.concatenate([(grad_w / n).ravel(), (grad_t / n).ravel()])
    return -c_value * avg_grad + theta


def exact_metrics(theta: np.ndarray, train_words: list[crfmod.Word], test_words: list[crfmod.Word], c_value: float) -> tuple[float, float]:
    obj = crfmod.objective_and_grad(theta, train_words, c_value)[0]
    crf = crfmod.LinearChainCRF.from_theta(theta)
    pred_words = [crf.decode(word.letters)[0] for word in test_words]
    _, word_acc = labels_to_word_metrics(np.concatenate(pred_words), test_words)
    return float(obj), float(1.0 - word_acc)


def run_stochastic_experiment(
    train_words: list[crfmod.Word],
    test_words: list[crfmod.Word],
    c_value: float,
    batch_size: int,
    steps: int,
    lr: float,
    momentum: float | None = None,
    mcmc_samples: int | None = None,
) -> dict[str, list[float]]:
    theta = np.zeros(crfmod.NUM_LABELS * crfmod.NUM_FEATURES + crfmod.NUM_LABELS * crfmod.NUM_LABELS)
    velocity = np.zeros_like(theta)
    rng = np.random.default_rng(0)
    passes = []
    objs = []
    word_errors = []
    for step in range(1, steps + 1):
        idx = rng.choice(len(train_words), size=batch_size, replace=False)
        batch = [train_words[i] for i in idx]
        if mcmc_samples is None:
            grad = crfmod.objective_and_grad(theta, batch, c_value)[1]
        else:
            grad = approximate_single_gradient(theta, batch, c_value, mcmc_samples)
        if momentum is None:
            theta -= lr * grad
        else:
            velocity = momentum * velocity - lr * grad
            theta += velocity
        obj, word_err = exact_metrics(theta, train_words, test_words, c_value)
        passes.append(step * batch_size / len(train_words))
        objs.append(obj)
        word_errors.append(word_err)
    return {"passes": passes, "objective": objs, "word_error": word_errors, "theta": theta.tolist()}


def run_lbfgs_trace(train_words: list[crfmod.Word], test_words: list[crfmod.Word], c_value: float, maxfun: int = 30) -> dict[str, list[float]]:
    theta0 = np.zeros(crfmod.NUM_LABELS * crfmod.NUM_FEATURES + crfmod.NUM_LABELS * crfmod.NUM_LABELS)
    trace = {"passes": [], "objective": [], "word_error": []}
    eval_count = {"n": 0}

    def func(theta: np.ndarray) -> float:
        eval_count["n"] += 1
        return crfmod.objective_and_grad(theta, train_words, c_value)[0]

    def grad(theta: np.ndarray) -> np.ndarray:
        return crfmod.objective_and_grad(theta, train_words, c_value)[1]

    def callback(theta: np.ndarray) -> None:
        obj, word_err = exact_metrics(theta, train_words, test_words, c_value)
        trace["passes"].append(float(eval_count["n"]))
        trace["objective"].append(obj)
        trace["word_error"].append(word_err)

    crfmod.fmin_tnc(
        func=func,
        x0=theta0,
        fprime=grad,
        messages=0,
        maxfun=maxfun,
        ftol=1e-3,
        pgtol=1e-5,
        bounds=None,
        callback=callback,
    )
    return trace


def save_stochastic_plot(path: Path, title: str, ylabel: str, traces: dict[str, dict[str, list[float]]], key: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    for name, trace in traces.items():
        plt.plot(trace["passes"], trace[key], marker="o", label=name)
    plt.xlabel("Effective passes")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def distort_word_images(words: list[crfmod.Word], limit: int) -> list[crfmod.Word]:
    transforms = []
    with (DATA_DIR / "transform.txt").open() as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            transforms.append(parts)
    selected = transforms[:limit]
    ops: dict[int, tuple[str, int, int | None]] = {}
    for parts in selected:
        if parts[0] == "r":
            _, idx, deg = parts
            ops[int(idx)] = ("r", int(deg), None)
        else:
            _, idx, dx, dy = parts
            ops[int(idx)] = ("t", int(dx), int(dy))
    out = []
    for word in words:
        x = word.letters.copy()
        op = ops.get(word.word_id)
        if op is not None:
            for i in range(x.shape[0]):
                img = x[i].reshape(16, 8, order="F").astype(np.float32)
                if op[0] == "r":
                    mat = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), op[1], 1.0)
                else:
                    mat = np.array([[1.0, 0.0, op[1]], [0.0, 1.0, op[2]]], dtype=np.float32)
                warped = cv2.warpAffine(img, mat, (img.shape[1], img.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
                x[i] = warped.reshape(-1, order="F")
        out.append(crfmod.Word(x, word.labels.copy(), word.ids.copy(), word.next_ids.copy(), word.word_id, word.positions.copy()))
    return out


def run_distortion_curve(best_crf_c: float, best_liblinear_c: float, levels: list[int]) -> dict[str, list[CurveResult]]:
    train_words, test_words = load_words()
    liblinear_src_train = TMP_DIR / "dist_train_struct.txt"
    curves = {"CRF": [], "SVM-MC": []}
    test_in = TMP_DIR / "test_liblinear.txt"
    write_liblinear_input(DATA_DIR / "test_struct.txt", test_in)

    for level in levels:
        distorted = distort_word_images(train_words, level)

        theta0 = np.zeros(crfmod.NUM_LABELS * crfmod.NUM_FEATURES + crfmod.NUM_LABELS * crfmod.NUM_LABELS)
        def func(theta: np.ndarray) -> float:
            return crfmod.objective_and_grad(theta, distorted, best_crf_c)[0]
        def grad(theta: np.ndarray) -> np.ndarray:
            return crfmod.objective_and_grad(theta, distorted, best_crf_c)[1]
        theta_opt, _, _ = crfmod.fmin_tnc(func=func, x0=theta0, fprime=grad, messages=0, maxfun=40, ftol=1e-3, pgtol=1e-5, bounds=None)
        crf = crfmod.LinearChainCRF.from_theta(theta_opt)
        pred_words = [crf.decode(w.letters)[0] for w in test_words]
        letter_acc, word_acc = labels_to_word_metrics(np.concatenate(pred_words), test_words)
        curves["CRF"].append(CurveResult(level, letter_acc, word_acc))

        with liblinear_src_train.open("w") as fout:
            for word in distorted:
                for label, vec in zip(word.labels, word.letters):
                    nz = np.flatnonzero(vec > 0.5)
                    feats = " ".join(f"{idx+1}:1" for idx in nz)
                    fout.write(f"{label+1} {feats}\n")
        model = TMP_DIR / f"dist_liblinear_{level}.model"
        pred = TMP_DIR / f"dist_liblinear_{level}.pred"
        run_command([str(LIBLINEAR_TRAIN), "-s", "4", "-B", "1", "-c", str(best_liblinear_c), str(liblinear_src_train), str(model)], ROOT)
        run_command([str(LIBLINEAR_PREDICT), str(test_in), str(model), str(pred)], ROOT)
        pred_labels = np.loadtxt(pred, dtype=int) - 1
        letter_acc, word_acc = labels_to_word_metrics(pred_labels, test_words)
        curves["SVM-MC"].append(CurveResult(level, letter_acc, word_acc))

    return curves


def save_distortion_plot(path: Path, title: str, ylabel: str, curves: dict[str, list[CurveResult]], attr: str) -> None:
    plt.figure(figsize=(7, 5))
    for name, vals in curves.items():
        plt.plot([v.c_value for v in vals], [getattr(v, attr) for v in vals], marker="o", label=name)
    plt.xlabel("Number of distorted training words")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def choose_best(results: list[CurveResult], attr: str) -> float:
    return max(results, key=lambda r: getattr(r, attr)).c_value


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    c_values = [1.0, 10.0, 100.0, 1000.0]
    partial_path = RESULT_DIR / "remaining_sections_partial.json"
    summary = {}

    q3 = {}
    q3["CRF"] = [r.__dict__ for r in run_crf_curve(c_values, maxfun=60)]
    q3["SVM-MC"] = [r.__dict__ for r in run_liblinear_curve(c_values)]
    q3["SVM-Struct"] = [r.__dict__ for r in run_svm_hmm_curve(c_values)]
    save_curve_plot(PLOTS_DIR / "q3_letter_accuracy.png", "Q3 Letter Accuracy", "Letter Accuracy", {k: [CurveResult(**x) for x in v] for k, v in q3.items()})
    save_curve_plot(PLOTS_DIR / "q3_word_accuracy.png", "Q3 Word Accuracy", "Word Accuracy", {k: [CurveResult(**x) for x in v] for k, v in q3.items()})
    summary["q3"] = q3
    with partial_path.open("w") as f:
        json.dump(summary, f, indent=2)

    best_crf_c = choose_best([CurveResult(**x) for x in q3["CRF"]], "letter_accuracy")
    q4 = {}
    train_words, test_words = load_words()
    q4["LBFGS"] = run_lbfgs_trace(train_words, test_words, best_crf_c, maxfun=20)
    q4["SGD"] = run_stochastic_experiment(train_words, test_words, best_crf_c, batch_size=32, steps=20, lr=0.01)
    q4["Momentum"] = run_stochastic_experiment(train_words, test_words, best_crf_c, batch_size=32, steps=20, lr=0.01, momentum=0.9)
    save_stochastic_plot(PLOTS_DIR / "q4_exact_objective.png", "Q4 Exact Objective", "Training objective", q4, "objective")
    save_stochastic_plot(PLOTS_DIR / "q4_exact_word_error.png", "Q4 Exact Word Error", "Word-wise error", q4, "word_error")
    summary["q4"] = q4
    with partial_path.open("w") as f:
        json.dump(summary, f, indent=2)

    q4_mcmc = {}
    q4_mcmc["LBFGS-exact"] = q4["LBFGS"]
    q4_mcmc["SGD-MCMC"] = run_stochastic_experiment(train_words, test_words, best_crf_c, batch_size=32, steps=20, lr=0.01, mcmc_samples=5)
    q4_mcmc["Momentum-MCMC"] = run_stochastic_experiment(train_words, test_words, best_crf_c, batch_size=32, steps=20, lr=0.01, momentum=0.9, mcmc_samples=5)
    save_stochastic_plot(PLOTS_DIR / "q4_mcmc_objective.png", "Q4 MCMC Objective", "Training objective", q4_mcmc, "objective")
    save_stochastic_plot(PLOTS_DIR / "q4_mcmc_word_error.png", "Q4 MCMC Word Error", "Word-wise error", q4_mcmc, "word_error")
    summary["q4_mcmc"] = q4_mcmc
    with partial_path.open("w") as f:
        json.dump(summary, f, indent=2)

    best_liblinear_c = choose_best([CurveResult(**x) for x in q3["SVM-MC"]], "letter_accuracy")
    q5_curves = run_distortion_curve(best_crf_c, best_liblinear_c, [0, 500, 1000, 1500, 2000])
    save_distortion_plot(PLOTS_DIR / "q5_letter_accuracy.png", "Q5 Letter Accuracy under Distortion", "Letter Accuracy", q5_curves, "letter_accuracy")
    save_distortion_plot(PLOTS_DIR / "q5_word_accuracy.png", "Q5 Word Accuracy under Distortion", "Word Accuracy", q5_curves, "word_accuracy")

    summary["q5"] = {k: [r.__dict__ for r in v] for k, v in q5_curves.items()}
    with (RESULT_DIR / "remaining_sections_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
