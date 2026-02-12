"""
Feature engineering for the Deep Pharma pipeline.
Converts raw CSV data into ML-ready feature matrices.

Supports:
- RDKit Morgan fingerprints (ECFP4)
- RDKit physicochemical descriptors
- TF-IDF + SVD on text columns
- CYP450 enzyme overlap features
- Numeric extraction from messy text (Half_Life, Protein_Binding)
- Categorical encoding
"""
import re
import warnings
import logging
from typing import Tuple, Optional, Dict, List

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
from pathlib import Path

from .config import (
    SMILES_COLS, TEXT_COLS, NUMERIC_COLS, CATEGORICAL_COLS,
    SIDE_EFFECTS, BINARY_TARGET_COLS, PRR_TARGET_COLS, SEVERITY_COL,
    ID_COL, ExperimentConfig, TEXT_FEATURE_SUFFIXES,
)

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
#  RDKit Features
# ═══════════════════════════════════════════════════════════════════════════════

def _safe_mol(smiles: str):
    """Parse SMILES to Mol, return None on failure."""
    from rdkit import Chem
    if pd.isna(smiles) or not isinstance(smiles, str) or len(smiles) == 0:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def compute_morgan_fingerprints(
    smiles_series: pd.Series,
    radius: int = 2,
    n_bits: int = 1024,
) -> np.ndarray:
    """Compute Morgan (ECFP) fingerprints as a dense numpy array."""
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    fps = np.zeros((len(smiles_series), n_bits), dtype=np.float32)
    n_failed = 0
    for i, smi in enumerate(smiles_series):
        mol = _safe_mol(smi)
        if mol is not None:
            fp = gen.GetFingerprintAsNumPy(mol)
            fps[i] = fp
        else:
            n_failed += 1
    if n_failed > 0:
        logger.warning(f"Morgan FP: {n_failed}/{len(smiles_series)} SMILES failed to parse")
    return fps


def compute_rdkit_descriptors(smiles_series: pd.Series) -> pd.DataFrame:
    """Compute a set of physicochemical descriptors using RDKit."""
    from rdkit.Chem import Descriptors, Lipinski

    desc_funcs = {
        "MolWt": Descriptors.MolWt,
        "LogP": Descriptors.MolLogP,
        "NumHDonors": Lipinski.NumHDonors,
        "NumHAcceptors": Lipinski.NumHAcceptors,
        "NumRotatableBonds": Descriptors.NumRotatableBonds,
        "TPSA": Descriptors.TPSA,
        "NumAromaticRings": Descriptors.NumAromaticRings,
        "NumHeavyAtoms": Descriptors.HeavyAtomCount,
        "FractionCSP3": Descriptors.FractionCSP3,
        "NumRings": Descriptors.RingCount,
    }

    results = {name: [] for name in desc_funcs}
    for smi in smiles_series:
        mol = _safe_mol(smi)
        for name, func in desc_funcs.items():
            try:
                results[name].append(func(mol) if mol is not None else np.nan)
            except Exception:
                results[name].append(np.nan)

    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════════════════════
#  Text Features (TF-IDF + SVD)
# ═══════════════════════════════════════════════════════════════════════════════

class TextFeaturizer:
    """Fit TF-IDF + SVD on text columns, transform to dense features."""

    def __init__(self, max_features: int = 200, n_components: int = 50):
        self.max_features = max_features
        self.n_components = n_components
        self.vectorizers: Dict[str, TfidfVectorizer] = {}
        self.svds: Dict[str, TruncatedSVD] = {}

    def fit_transform(self, df: pd.DataFrame, text_cols: List[str]) -> np.ndarray:
        arrays = []
        for col in text_cols:
            series = df[col].fillna("").astype(str)
            tfidf = TfidfVectorizer(
                max_features=self.max_features,
                stop_words="english",
                sublinear_tf=True,
                ngram_range=(1, 2),
            )
            X_tfidf = tfidf.fit_transform(series)

            n_comp = min(self.n_components, X_tfidf.shape[1] - 1, X_tfidf.shape[0] - 1)
            if n_comp < 1:
                n_comp = 1
            svd = TruncatedSVD(n_components=n_comp, random_state=42)
            X_svd = svd.fit_transform(X_tfidf)

            self.vectorizers[col] = tfidf
            self.svds[col] = svd
            arrays.append(X_svd)
            logger.info(f"  TF-IDF+SVD on '{col}': {X_svd.shape[1]} components "
                        f"({svd.explained_variance_ratio_.sum():.2%} variance)")

        return np.hstack(arrays)

    def transform(self, df: pd.DataFrame, text_cols: List[str]) -> np.ndarray:
        arrays = []
        for col in text_cols:
            series = df[col].fillna("").astype(str)
            X_tfidf = self.vectorizers[col].transform(series)
            X_svd = self.svds[col].transform(X_tfidf)
            arrays.append(X_svd)
        return np.hstack(arrays)


# ═══════════════════════════════════════════════════════════════════════════════
#  Numeric Feature Extraction
# ═══════════════════════════════════════════════════════════════════════════════

def extract_numeric_from_text(series: pd.Series) -> pd.Series:
    """Extract first numeric value from text (e.g., '6-8 hours' -> 7.0)."""
    def _parse(val):
        if pd.isna(val):
            return np.nan
        val = str(val)
        # Try range: "6-8" -> average
        range_match = re.findall(r'(\d+\.?\d*)\s*[-–to]+\s*(\d+\.?\d*)', val)
        if range_match:
            nums = [float(x) for x in range_match[0]]
            return np.mean(nums)
        # Single number
        num_match = re.findall(r'(\d+\.?\d*)', val)
        if num_match:
            return float(num_match[0])
        return np.nan
    return series.apply(_parse)


def extract_protein_binding(series: pd.Series) -> pd.Series:
    """Extract protein binding percentage from text."""
    def _parse(val):
        if pd.isna(val):
            return np.nan
        val = str(val)
        pct_match = re.findall(r'(\d+\.?\d*)\s*%', val)
        if pct_match:
            return float(pct_match[0])
        # Try range
        range_match = re.findall(r'(\d+\.?\d*)\s*[-–to]+\s*(\d+\.?\d*)', val)
        if range_match:
            return np.mean([float(x) for x in range_match[0]])
        num_match = re.findall(r'(\d+\.?\d*)', val)
        if num_match:
            return float(num_match[0])
        return np.nan
    return series.apply(_parse)


# ═══════════════════════════════════════════════════════════════════════════════
#  CYP450 Enzyme Features
# ═══════════════════════════════════════════════════════════════════════════════

KNOWN_CYP_ENZYMES = [
    "CYP1A2", "CYP2A6", "CYP2B6", "CYP2C8", "CYP2C9", "CYP2C19",
    "CYP2D6", "CYP2E1", "CYP3A4", "CYP3A5",
]


def parse_cyp_enzymes(series: pd.Series) -> pd.DataFrame:
    """One-hot encode CYP450 enzymes mentioned in text."""
    result = pd.DataFrame(0, index=series.index,
                          columns=[f"has_{e}" for e in KNOWN_CYP_ENZYMES])
    for i, val in enumerate(series):
        if pd.isna(val):
            continue
        val_upper = str(val).upper()
        for enz in KNOWN_CYP_ENZYMES:
            if enz.upper() in val_upper:
                result.iloc[i][f"has_{enz}"] = 1
    return result


def compute_cyp_overlap(df: pd.DataFrame) -> pd.DataFrame:
    """Compute CYP450 overlap features between Drug A and Drug B."""
    cyp_a = parse_cyp_enzymes(df["CYP450_Enzymes_A"])
    cyp_b = parse_cyp_enzymes(df["CYP450_Enzymes_B"])

    # Overlap (both drugs share the same enzyme)
    overlap = (cyp_a.values & cyp_b.values).astype(np.float32)
    overlap_df = pd.DataFrame(
        overlap,
        columns=[f"cyp_overlap_{e}" for e in KNOWN_CYP_ENZYMES],
        index=df.index,
    )

    # Summary stats
    overlap_df["cyp_overlap_count"] = overlap.sum(axis=1)
    overlap_df["cyp_a_count"] = cyp_a.values.sum(axis=1)
    overlap_df["cyp_b_count"] = cyp_b.values.sum(axis=1)
    overlap_df["cyp_union_count"] = ((cyp_a.values | cyp_b.values).sum(axis=1))
    overlap_df["cyp_jaccard"] = np.where(
        overlap_df["cyp_union_count"] > 0,
        overlap_df["cyp_overlap_count"] / overlap_df["cyp_union_count"],
        0.0,
    )

    return overlap_df


# ═══════════════════════════════════════════════════════════════════════════════
#  Categorical Features
# ═══════════════════════════════════════════════════════════════════════════════

class CategoricalEncoder:
    """Label-encode categorical columns, fit on train, transform test."""

    def __init__(self):
        self.encoders: Dict[str, LabelEncoder] = {}

    def fit_transform(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        result = pd.DataFrame(index=df.index)
        for col in cols:
            le = LabelEncoder()
            vals = df[col].fillna("__MISSING__").astype(str)
            result[f"{col}_enc"] = le.fit_transform(vals)
            self.encoders[col] = le
        return result

    def transform(self, df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        result = pd.DataFrame(index=df.index)
        for col in cols:
            le = self.encoders[col]
            vals = df[col].fillna("__MISSING__").astype(str)
            # Handle unseen categories
            known = set(le.classes_)
            vals = vals.apply(lambda x: x if x in known else "__MISSING__")
            if "__MISSING__" not in known:
                le.classes_ = np.append(le.classes_, "__MISSING__")
            result[f"{col}_enc"] = le.transform(vals)
        return result


# ═══════════════════════════════════════════════════════════════════════════════
#  Master Feature Builder
# ═══════════════════════════════════════════════════════════════════════════════

class FeatureBuilder:
    """
    Orchestrates all feature engineering.
    Call fit_transform(train_df) then transform(test_df).
    Saves/loads fitted state for reproducibility.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.text_featurizer = TextFeaturizer(
            max_features=config.tfidf_max_features,
            n_components=config.tfidf_svd_components,
        )
        self.cat_encoder = CategoricalEncoder()
        self.scaler = StandardScaler()
        self._feature_names: List[str] = []
        self._is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        logger.info("=" * 50)
        logger.info("Feature Engineering: fit_transform")
        logger.info("=" * 50)
        parts = []
        names = []

        # 1) Morgan fingerprints
        if self.config.use_morgan_fp:
            logger.info("Computing Morgan fingerprints...")
            for side in ["A", "B"]:
                fp = compute_morgan_fingerprints(
                    df[f"SMILES_{side}"],
                    radius=self.config.morgan_radius,
                    n_bits=self.config.morgan_nbits,
                )
                parts.append(fp)
                names.extend([f"morgan_{side}_{i}" for i in range(fp.shape[1])])

        # 2) RDKit descriptors
        if self.config.use_rdkit_descriptors:
            logger.info("Computing RDKit descriptors...")
            for side in ["A", "B"]:
                desc = compute_rdkit_descriptors(df[f"SMILES_{side}"])
                parts.append(desc.values.astype(np.float32))
                names.extend([f"rdkit_{side}_{c}" for c in desc.columns])

        # 3) Numeric features
        logger.info("Extracting numeric features...")
        num_feats = []
        for side in ["A", "B"]:
            hl = extract_numeric_from_text(df[f"Half_Life_{side}"])
            pb = extract_protein_binding(df[f"Protein_Binding_{side}"])
            num_feats.extend([hl, pb])
            names.extend([f"Half_Life_{side}_num", f"Protein_Binding_{side}_num"])
        num_arr = np.column_stack([s.values for s in num_feats]).astype(np.float32)

        # Interaction features from numerics
        hl_diff = num_feats[0].values - num_feats[2].values  # HL_A - HL_B
        hl_ratio = np.where(num_feats[2].values != 0,
                            num_feats[0].values / (num_feats[2].values + 1e-8), 0)
        pb_diff = num_feats[1].values - num_feats[3].values  # PB_A - PB_B
        interactions = np.column_stack([hl_diff, hl_ratio, pb_diff]).astype(np.float32)
        num_arr = np.hstack([num_arr, interactions])
        names.extend(["HL_diff", "HL_ratio", "PB_diff"])

        # Fill NaN and scale
        num_arr = np.nan_to_num(num_arr, nan=0.0)
        num_arr = self.scaler.fit_transform(num_arr)
        parts.append(num_arr)

        # 4) CYP450 overlap
        if self.config.use_cyp_overlap:
            logger.info("Computing CYP450 overlap features...")
            cyp = compute_cyp_overlap(df)
            parts.append(cyp.values.astype(np.float32))
            names.extend(cyp.columns.tolist())

        # 5) Categorical
        logger.info("Encoding categorical features...")
        cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
        if cat_cols:
            cat_feats = self.cat_encoder.fit_transform(df, cat_cols)
            parts.append(cat_feats.values.astype(np.float32))
            names.extend(cat_feats.columns.tolist())

        # 6) TF-IDF + SVD on text
        if self.config.use_tfidf:
            logger.info("Computing TF-IDF + SVD text features...")
            text_cols = [c for c in TEXT_COLS if c in df.columns]
            if text_cols:
                text_feats = self.text_featurizer.fit_transform(df, text_cols)
                parts.append(text_feats.astype(np.float32))
                for col in text_cols:
                    n_comp = self.text_featurizer.svds[col].n_components
                    names.extend([f"tfidf_{col}_{i}" for i in range(n_comp)])

        X = np.hstack(parts)
        self._feature_names = names
        self._is_fitted = True
        logger.info(f"✅ Final feature matrix: {X.shape} ({len(names)} features)")
        return X

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self._is_fitted, "Must call fit_transform first!"
        logger.info("Feature Engineering: transform (test)")
        parts = []

        # 1) Morgan fingerprints
        if self.config.use_morgan_fp:
            for side in ["A", "B"]:
                fp = compute_morgan_fingerprints(
                    df[f"SMILES_{side}"],
                    radius=self.config.morgan_radius,
                    n_bits=self.config.morgan_nbits,
                )
                parts.append(fp)

        # 2) RDKit descriptors
        if self.config.use_rdkit_descriptors:
            for side in ["A", "B"]:
                desc = compute_rdkit_descriptors(df[f"SMILES_{side}"])
                parts.append(desc.values.astype(np.float32))

        # 3) Numeric
        num_feats = []
        for side in ["A", "B"]:
            hl = extract_numeric_from_text(df[f"Half_Life_{side}"])
            pb = extract_protein_binding(df[f"Protein_Binding_{side}"])
            num_feats.extend([hl, pb])
        num_arr = np.column_stack([s.values for s in num_feats]).astype(np.float32)
        hl_diff = num_feats[0].values - num_feats[2].values
        hl_ratio = np.where(num_feats[2].values != 0,
                            num_feats[0].values / (num_feats[2].values + 1e-8), 0)
        pb_diff = num_feats[1].values - num_feats[3].values
        interactions = np.column_stack([hl_diff, hl_ratio, pb_diff]).astype(np.float32)
        num_arr = np.hstack([num_arr, interactions])
        num_arr = np.nan_to_num(num_arr, nan=0.0)
        num_arr = self.scaler.transform(num_arr)
        parts.append(num_arr)

        # 4) CYP450
        if self.config.use_cyp_overlap:
            cyp = compute_cyp_overlap(df)
            parts.append(cyp.values.astype(np.float32))

        # 5) Categorical
        cat_cols = [c for c in CATEGORICAL_COLS if c in df.columns]
        if cat_cols:
            cat_feats = self.cat_encoder.transform(df, cat_cols)
            parts.append(cat_feats.values.astype(np.float32))

        # 6) TF-IDF
        if self.config.use_tfidf:
            text_cols = [c for c in TEXT_COLS if c in df.columns]
            if text_cols:
                text_feats = self.text_featurizer.transform(df, text_cols)
                parts.append(text_feats.astype(np.float32))

        X = np.hstack(parts)
        logger.info(f"✅ Test feature matrix: {X.shape}")
        return X

    @property
    def feature_names(self) -> List[str]:
        return self._feature_names

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"💾 FeatureBuilder saved to {path}")

    @classmethod
    def load(cls, path: Path) -> "FeatureBuilder":
        with open(path, "rb") as f:
            return pickle.load(f)
