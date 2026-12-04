"""
Feature fusion for the hybrid classifier (Phase 3 of the pipeline).

Combines the semantic branch's embedding (EfficientNet-B0, 256-d) and the
temporal branch's embedding (CNN+LSTM, 256-d) into a single fused feature
vector, per the proposal's methodology:
  4. Data Preprocessing   -> normalize/scale (handled by StandardScaler in
                              train_fusion.py / test_fusion.py, not here)
  5. Feature Fusion       -> concatenate branch embeddings with adaptive
                              weighting (build_fused_vector below)
  6. Distribution Matching -> statistical distance from the learned "real"
                              media distribution, appended as one extra
                              engineered feature (DistributionMatcher below)

Handcrafted forensic features (SRM, landmark motion, statistical texture,
rPPG) are appended into this same fused vector once
src/features/forensic_extractor.py lands — build_fused_vector() already
accepts an optional forensic_embeddings array for exactly that reason, so
train_fusion.py / test_fusion.py won't need structural changes when that
branch is ready.
"""

import numpy as np
from sklearn.covariance import LedoitWolf

# Canonical Feature Representation Contract (must match config/config.yaml and trained SVM bundle)
SEMANTIC_DIM = 256
TEMPORAL_DIM = 256
FORENSIC_DIM = 63  # 24 SRM + 21 LBP/texture + 12 Landmark Motion + 4 rPPG + 2 Validity Flags
BASE_FUSED_DIM = SEMANTIC_DIM + TEMPORAL_DIM + FORENSIC_DIM  # 575-D
DISTRIBUTION_DIM = 1  # Ledoit-Wolf Mahalanobis distance scalar
FINAL_FUSED_DIM = BASE_FUSED_DIM + DISTRIBUTION_DIM  # 576-D


class BaseDistributionMatcher:
    """Interface for distribution-matching modules (Mahalanobis, future MMD extensions)."""

    metric_name = "base"

    def fit(self, real_embeddings):
        raise NotImplementedError

    def score(self, embeddings):
        raise NotImplementedError


class MaximumMeanDiscrepancyExtension(BaseDistributionMatcher):
    """
    Placeholder research extension interface for Maximum Mean Discrepancy (MMD).

    Kept strictly separate from Ledoit-Wolf Mahalanobis DistributionMatcher so MMD
    can be evaluated later without renaming or breaking existing trained artifacts.
    """

    metric_name = "mmd_rbf"

    def __init__(self, gamma=None):
        self.gamma = gamma
        self.reference_embeddings_ = None

    def fit(self, real_embeddings):
        raise NotImplementedError(
            "MaximumMeanDiscrepancyExtension is a research extension interface and has not been activated."
        )

    def score(self, embeddings):
        raise NotImplementedError(
            "MaximumMeanDiscrepancyExtension is a research extension interface and has not been activated."
        )


def validate_feature_dimensions(
    semantic_embeddings=None,
    temporal_embeddings=None,
    forensic_embeddings=None,
    distribution_scores=None,
    require_full=False,
):
    """
    Validate shapes of multi-modal branch arrays against the canonical feature contract.

    Returns the verified sample count (N) and total concatenated dimension.
    """
    sample_count = None
    total_dim = 0

    if semantic_embeddings is not None and semantic_embeddings.shape[1] > 0:
        if semantic_embeddings.ndim != 2 or semantic_embeddings.shape[1] != SEMANTIC_DIM:
            raise ValueError(
                f"Expected semantic embeddings shape [N, {SEMANTIC_DIM}], got {semantic_embeddings.shape}."
            )
        sample_count = semantic_embeddings.shape[0]
        total_dim += semantic_embeddings.shape[1]
    elif require_full:
        raise ValueError(f"Semantic embeddings are required with width {SEMANTIC_DIM}.")

    if temporal_embeddings is not None and temporal_embeddings.shape[1] > 0:
        if temporal_embeddings.ndim != 2 or temporal_embeddings.shape[1] != TEMPORAL_DIM:
            raise ValueError(
                f"Expected temporal embeddings shape [N, {TEMPORAL_DIM}], got {temporal_embeddings.shape}."
            )
        if sample_count is not None and temporal_embeddings.shape[0] != sample_count:
            raise ValueError("Sample count mismatch between semantic and temporal embeddings.")
        sample_count = temporal_embeddings.shape[0]
        total_dim += temporal_embeddings.shape[1]
    elif require_full:
        raise ValueError(f"Temporal embeddings are required with width {TEMPORAL_DIM}.")

    if forensic_embeddings is not None and forensic_embeddings.shape[1] > 0:
        if forensic_embeddings.ndim != 2 or forensic_embeddings.shape[1] != FORENSIC_DIM:
            raise ValueError(
                f"Expected forensic embeddings shape [N, {FORENSIC_DIM}], got {forensic_embeddings.shape}."
            )
        if sample_count is not None and forensic_embeddings.shape[0] != sample_count:
            raise ValueError("Sample count mismatch with forensic embeddings.")
        sample_count = forensic_embeddings.shape[0]
        total_dim += forensic_embeddings.shape[1]
    elif require_full:
        raise ValueError(f"Forensic features are required with width {FORENSIC_DIM}.")

    if distribution_scores is not None:
        dist_arr = np.asarray(distribution_scores).reshape(-1, 1)
        if sample_count is not None and dist_arr.shape[0] != sample_count:
            raise ValueError("Sample count mismatch with distribution scores.")
        total_dim += DISTRIBUTION_DIM
    elif require_full:
        raise ValueError(f"Distribution score (1-D) is required for full {FINAL_FUSED_DIM}-D vector.")

    if require_full and total_dim != FINAL_FUSED_DIM:
        raise ValueError(
            f"Full fused vector must have {FINAL_FUSED_DIM} dimensions, got {total_dim}."
        )

    return sample_count, total_dim


class DistributionMatcher(BaseDistributionMatcher):
    metric_name = "mahalanobis_ledoit_wolf"
    """
    Learns the distribution of "real" media in fused-embedding space from
    the training set, then scores any new sample by its statistical
    distance from that learned distribution (Mahalanobis distance).

    Per the proposal: "During training, the system learns the distribution
    of the features of genuine media content... If there are significant
    differences [from a query sample], it indicates AI-generated media
    content." That distance is exposed here as one additional feature for
    the downstream classifier to weigh, rather than a hard-coded threshold
    — the SVM learns how much to trust it during train_fusion.py's fit.

    Covariance is estimated with Ledoit-Wolf shrinkage rather than the raw
    sample covariance. This matters a lot here specifically: "real" videos
    are the minority class (Celeb-DF v2 is ~86% fake / ~14% real, and DFDC's
    sample set isn't much better), so the number of real-class TRAINING
    examples this fits on can easily be smaller than the fused vector's
    dimensionality (256 semantic + 256 temporal = 512-d, before forensic
    features are even added). A plain sample covariance is singular in that
    regime and a small fixed ridge term (tried initially) doesn't reliably
    fix it — a synthetic sanity test with n=40 real samples in 512-d
    produced wildly unstable distances (two orders of magnitude apart for a
    mild, controlled mean shift). Ledoit-Wolf shrinkage is the standard,
    well-conditioned fix for exactly this n << d regime and shrinks toward
    a scaled identity by a data-driven amount rather than a hand-picked
    constant.
    """

    def __init__(self):
        self.mean_ = None
        self.inv_cov_ = None

    def fit(self, real_embeddings):
        real_embeddings = np.nan_to_num(np.asarray(real_embeddings, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if len(real_embeddings) < 2:
            raise ValueError(
                "DistributionMatcher.fit needs at least 2 real-class "
                f"samples, got {len(real_embeddings)}."
            )

        self.mean_ = real_embeddings.mean(axis=0)
        estimator = LedoitWolf().fit(real_embeddings)
        # LedoitWolf already exposes the (well-conditioned) inverse of its
        # shrunk covariance estimate directly -- no separate np.linalg.inv
        # call needed.
        self.inv_cov_ = estimator.precision_
        return self

    def score(self, embeddings):
        """
        Returns the Mahalanobis distance of each row in `embeddings` from
        the learned real-media distribution. Higher = less like genuine
        media = more suspicious.
        """
        if self.mean_ is None:
            raise RuntimeError("DistributionMatcher.fit() must be called before score().")

        embeddings = np.nan_to_num(np.asarray(embeddings, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        diff = embeddings - self.mean_
        left = diff @ self.inv_cov_
        dist_sq = np.einsum("ij,ij->i", left, diff)
        dist_sq = np.nan_to_num(np.clip(dist_sq, a_min=0, a_max=None), nan=0.0, posinf=0.0, neginf=0.0)
        return np.sqrt(dist_sq)


def build_fused_vector(semantic_embeddings=None, temporal_embeddings=None,
                        semantic_weight=1.0, temporal_weight=1.0,
                        forensic_embeddings=None, forensic_weight=1.0,
                        distribution_scores=None, validate_dims=False):
    """
    Concatenates branch embeddings into one fused vector per sample, with
    each branch scaled by its configured weight before concatenation
    (config.yaml's models.fusion.semantic_weight / temporal_weight /
    forensic_weight).

    Accepts optional/empty [N, 0] arrays for any branch so systematic ablation
    configurations can exclude individual branches cleanly while asserting exact
    dimensions when validate_dims=True.
    """
    parts = []
    sem_arr = None
    temp_arr = None
    for_arr = None

    if semantic_embeddings is not None:
        sem_arr = np.nan_to_num(np.asarray(semantic_embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if sem_arr.ndim != 2:
            raise ValueError(f"semantic_embeddings must be 2D, got shape {sem_arr.shape}.")
        if sem_arr.shape[1] > 0:
            if validate_dims and sem_arr.shape[1] != SEMANTIC_DIM:
                raise ValueError(f"Expected semantic dim {SEMANTIC_DIM}, got {sem_arr.shape[1]}.")
            parts.append(sem_arr * semantic_weight)

    if temporal_embeddings is not None:
        temp_arr = np.nan_to_num(np.asarray(temporal_embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if temp_arr.ndim != 2:
            raise ValueError(f"temporal_embeddings must be 2D, got shape {temp_arr.shape}.")
        if temp_arr.shape[1] > 0:
            if validate_dims and temp_arr.shape[1] != TEMPORAL_DIM:
                raise ValueError(f"Expected temporal dim {TEMPORAL_DIM}, got {temp_arr.shape[1]}.")
            parts.append(temp_arr * temporal_weight)

    if forensic_embeddings is not None:
        for_arr = np.nan_to_num(np.asarray(forensic_embeddings, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        if for_arr.ndim != 2:
            raise ValueError(f"forensic_embeddings must be 2D, got shape {for_arr.shape}.")
        if for_arr.shape[1] > 0:
            if validate_dims and for_arr.shape[1] != FORENSIC_DIM:
                raise ValueError(f"Expected forensic dim {FORENSIC_DIM}, got {for_arr.shape[1]}.")
            parts.append(for_arr * forensic_weight)

    if not parts:
        raise ValueError("At least one non-empty branch embedding array must be provided to build_fused_vector().")

    if validate_dims:
        validate_feature_dimensions(
            sem_arr if (sem_arr is not None and sem_arr.shape[1] > 0) else None,
            temp_arr if (temp_arr is not None and temp_arr.shape[1] > 0) else None,
            for_arr if (for_arr is not None and for_arr.shape[1] > 0) else None,
            distribution_scores=distribution_scores,
            require_full=(
                sem_arr is not None and sem_arr.shape[1] > 0
                and temp_arr is not None and temp_arr.shape[1] > 0
                and for_arr is not None and for_arr.shape[1] > 0
                and distribution_scores is not None
            ),
        )

    fused = np.concatenate(parts, axis=1)

    if distribution_scores is not None:
        distribution_scores = np.nan_to_num(np.asarray(distribution_scores, dtype=np.float32).reshape(-1, 1), nan=0.0, posinf=0.0, neginf=0.0)
        fused = np.concatenate([fused, distribution_scores], axis=1)

    return np.nan_to_num(fused, nan=0.0, posinf=0.0, neginf=0.0)
