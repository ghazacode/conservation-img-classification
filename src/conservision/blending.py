"""Level 2 of the ensemble: a weighted geometric mean of a few prediction sources.

Why a second level?
    Fine-tuned runs only have honest predictions for the fold-0 images (3,183 images,
    28 sites). A full stacker fitted there has ~240 numbers to learn and overfits those
    few sites. The blend instead combines a level-1 stack (fitted on all 16,488 images)
    with the fine-tuned runs and learns only one weight per source plus one temperature:

        log p_blend = (w_1 log p_1 + ... + w_K log p_K) / T,   w >= 0, sum(w) = 1

How sure are we?
    The blend is scored with site-grouped cross-validation, then compared with a
    reference (the best single source, or an earlier blend via `--vs`). A site
    bootstrap resamples the sites 1,000 times and counts how often the blend wins,
    because with only 28 sites a small gain can be luck.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

from .config import BlendConfig, Config
from .evaluator import Evaluator
from .sources import OOF_FILE, TEST_FILE, PredictionSource, PredictionSources, probability_frame
from .submission import SubmissionWriter
from .utils import clip_and_normalise, get_logger, save_json, softmax


class LogLinearBlender:
    """Weights on the simplex (via softmax) + a temperature, fitted by L-BFGS on log loss."""

    def __init__(self, max_iter: int = 200):
        self.max_iter = max_iter
        self.weights: np.ndarray | None = None
        self.temperature: float = 1.0

    @staticmethod
    def _logits(log_probs: torch.Tensor, theta: torch.Tensor, log_t: torch.Tensor) -> torch.Tensor:
        # softmax(theta) keeps the weights positive and summing to 1; exp(log_t) keeps T > 0.
        return torch.einsum("k,knc->nc", torch.softmax(theta, dim=0), log_probs) / torch.exp(log_t)

    def fit(self, log_probs: np.ndarray, y: np.ndarray) -> "LogLinearBlender":
        """log_probs: (K sources, N images, C classes) log-probabilities; y: (N,) labels."""
        # torch.tensor copies: pandas can hand back read-only arrays, which torch warns about.
        lp = torch.tensor(np.asarray(log_probs, dtype=np.float64))
        yt = torch.tensor(np.asarray(y, dtype=np.int64))
        theta = torch.zeros(lp.shape[0], dtype=torch.float64, requires_grad=True)  # start: equal weights
        log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)  # start: T = 1
        opt = torch.optim.LBFGS([theta, log_t], lr=0.5, max_iter=self.max_iter, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(self._logits(lp, theta, log_t), yt)
            loss.backward()
            return loss

        opt.step(closure)
        self.weights = torch.softmax(theta, dim=0).detach().numpy()
        self.temperature = float(torch.exp(log_t).item())
        return self

    def predict(self, log_probs: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Call fit() before predict().")
        z = np.tensordot(self.weights, np.asarray(log_probs, dtype=np.float64), axes=1)
        return softmax(z, self.temperature)


def site_splits(sites: np.ndarray, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold by camera site: a site is never on both the fitting and the scoring side."""
    sites = np.asarray(sites)
    n = min(n_folds, len(np.unique(sites)))
    if n < 2:
        raise ValueError("Site-grouped CV needs images from at least 2 sites.")
    return list(GroupKFold(n_splits=n).split(np.zeros(len(sites)), groups=sites))


def site_bootstrap_win_rate(
    loss_new: np.ndarray, loss_ref: np.ndarray, sites: np.ndarray, n_boot: int, seed: int = 0
) -> float:
    """Share of site resamples in which the new predictions have the lower mean log loss.

    Whole sites are resampled with replacement (not single images), because images
    from one camera are strongly alike: the site, not the image, is the unit of luck.
    """
    per_site = (
        pd.DataFrame({"site": sites, "new": loss_new, "ref": loss_ref})
        .groupby("site")[["new", "ref"]].sum()
    )
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(per_site), size=(n_boot, len(per_site)))
    # Both sums run over the same resampled images, so comparing sums = comparing means.
    new = per_site["new"].to_numpy()[pick].sum(axis=1)
    ref = per_site["ref"].to_numpy()[pick].sum(axis=1)
    return float((new < ref).mean())


def per_image_log_loss(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = clip_and_normalise(np.asarray(probs, dtype=np.float64))
    return -np.log(p[np.arange(len(y)), y])


class BlendExperiment:
    def __init__(self, cfg: Config, output_dir: Path):
        self.cfg = cfg
        self.classes = cfg.classes
        self.output_dir = Path(output_dir)
        self.evaluator = Evaluator(cfg.classes)
        self.logger = get_logger()

    def _log_probs(self, sources: list[PredictionSource], ids: list[str], split: str) -> np.ndarray:
        """(K, N, C) log-probabilities of every source for the given ids, in order."""
        blocks = []
        for src in sources:
            df = (src.train if split == "train" else src.test).set_index("id")
            missing = set(ids) - set(df.index)
            if missing:
                raise KeyError(f"{src.spec} has no {split} prediction for {len(missing)} images, e.g. {sorted(missing)[:3]}")
            blocks.append(np.log(clip_and_normalise(df.loc[ids, self.classes].to_numpy(dtype=np.float64))))
        return np.stack(blocks)

    def run(
        self, specs: list[str], train_df: pd.DataFrame, test_ids: list[str], name: str,
        vs: str | None = None, write_submission: bool = True,
    ) -> dict:
        if not specs:
            raise ValueError("A blend needs at least one source.")
        loader = PredictionSources(self.output_dir, self.classes)
        sources = [loader.load(s) for s in specs]

        # Rows = training images that EVERY source predicted honestly (fold 0 when runs take part).
        common = set(train_df["id"])
        for src in sources:
            common &= set(src.train["id"])
        rows = train_df[train_df["id"].isin(common)].reset_index(drop=True)
        if rows.empty:
            raise ValueError(f"The sources {specs} share no training images.")
        ids, y, sites = rows["id"].tolist(), rows["label_idx"].to_numpy(), rows["site"].to_numpy()
        L = self._log_probs(sources, ids, "train")
        self.logger.info("Blend '%s': %d images from %d sites, %d sources", name, len(ids), len(set(sites)), len(specs))

        # Honest score: weights fitted on some sites, scored on the others.
        oof = np.zeros((len(ids), len(self.classes)))
        cv_weights = []
        for tr, va in site_splits(sites, self.cfg.blend.cv_folds):
            fold_blend = LogLinearBlender().fit(L[:, tr], y[tr])
            oof[va] = fold_blend.predict(L[:, va])
            cv_weights.append([round(float(w), 4) for w in fold_blend.weights])
        metrics = self.evaluator.compute_metrics(oof, y)
        final = LogLinearBlender().fit(L, y)  # the weights used for the test predictions

        singles = {spec: float(per_image_log_loss(np.exp(L[k]), y).mean()) for k, spec in enumerate(specs)}
        reference, gain, win_rate, n_compared, same = self._compare(oof, ids, y, sites, singles, vs, loader)
        worth = not same and gain >= self.cfg.blend.min_gain and win_rate >= self.cfg.blend.min_win_rate

        out_dir = self.output_dir / "blend" / name
        out_dir.mkdir(parents=True, exist_ok=True)
        probability_frame(ids, oof, self.classes).to_csv(out_dir / OOF_FILE, index=False)
        test_probs = final.predict(self._log_probs(sources, test_ids, "test"))
        probability_frame(test_ids, test_probs, self.classes).to_csv(out_dir / TEST_FILE, index=False)

        result = {
            "name": name, "sources": specs, "n_images": len(ids), "n_sites": int(len(set(sites))),
            "weights": {spec: round(float(w), 4) for spec, w in zip(specs, final.weights)},
            "temperature": round(final.temperature, 4), "cv_weights": cv_weights,
            "cv_log_loss": metrics["log_loss"], "cv_accuracy": metrics["accuracy"], "per_class": metrics["per_class"],
            "single_source_log_loss": singles, "reference": reference, "n_compared": n_compared,
            "gain_vs_reference": gain, "win_rate": win_rate, "worth_submitting": bool(worth),
            "same_as_reference": same,
        }
        if write_submission:
            out = out_dir / "submission.csv"
            SubmissionWriter(self.cfg.resolve(self.cfg.paths.submission_format_csv), self.classes).write(
                test_ids, test_probs, out
            )
            result["submission"] = str(out)
        save_json(result, out_dir / "metrics.json")
        return result

    def _compare(self, oof, ids, y, sites, singles, vs, loader) -> tuple[str, float, float, int, bool]:
        """Gain and bootstrap win rate against `vs`, or against the best single source.

        Also says whether the blend's validation predictions equal the reference's. That is
        the case for a blend of 100%-data models (`run:...@full`) against the same blend of
        their fold-0 versions: @full sources reuse the fold-0 validation predictions, so the
        gain is 0 by construction and the win rate is rounding noise.
        """
        new_loss = per_image_log_loss(oof, y)
        if vs is None:
            reference = min(singles, key=singles.get)
            ref = loader.load(reference).train.set_index("id").loc[ids, self.classes].to_numpy()
            keep = np.ones(len(ids), dtype=bool)
        else:
            reference = vs
            ref_df = loader.load(vs).train.set_index("id")
            keep = np.array([i in ref_df.index for i in ids])
            if not keep.any():
                raise ValueError(f"'{vs}' has no predictions for the images of this blend.")
            ref = ref_df.loc[[i for i, k in zip(ids, keep) if k], self.classes].to_numpy()
        ref_loss = per_image_log_loss(ref, y[keep])
        gain = float(ref_loss.mean() - new_loss[keep].mean())
        win_rate = site_bootstrap_win_rate(new_loss[keep], ref_loss, sites[keep], self.cfg.blend.bootstrap)
        same = np.allclose(oof[keep], ref, atol=1e-6)
        return reference, gain, win_rate, int(keep.sum()), same


def blend_verdict(res: dict, b: BlendConfig) -> str:
    """The console line that says whether a blend is worth one of the limited leaderboard submissions."""
    if res["same_as_reference"]:
        why = (" (its 100%-data models reuse the fold-0 validation predictions)"
               if any(s.endswith("@full") for s in res["sources"]) else "")
        return (f"Same validation predictions as the reference{why}, so validation cannot tell them apart:"
                " judge this blend on the leaderboard.")
    verdict = ("WORTH SUBMITTING" if res["worth_submitting"]
               else f"not worth a submission (needs gain >= {b.min_gain} and >= {b.min_win_rate:.0%} wins)")
    return (f"Gain vs reference: {res['gain_vs_reference']:.4f} | wins in {res['win_rate']:.1%} "
            f"of {b.bootstrap} site resamples -> {verdict}")
