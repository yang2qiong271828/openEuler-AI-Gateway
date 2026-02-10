"""
Q-MALA Dataset and DataLoader for CESNET-QUIC22

Provides data loading utilities for training Q-MALA on QUIC traffic classification.

Features:
- Loads preprocessed sequence data from Parquet files
- Normalizes Packet Lengths and IAT
- Handles variable-length sequences with padding/truncation
- Supports class-balanced sampling for long-tail distribution
"""

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import json


class QUICSequenceDataset(Dataset):
    """
    Dataset for QUIC traffic sequences.
    
    Expects data with packet sequences containing:
    - Packet Lengths (PL)
    - Inter-Arrival Times (IAT)
    - Direction (DIR)
    
    Args:
        sequences: List of sequences, each is (L, 3) or list of [PL, IAT, DIR]
        labels: List of integer labels
        seq_len: Target sequence length (pad/truncate to this)
        normalize: Whether to normalize features
        pl_max: Maximum packet length for normalization (default: MTU 1500)
        iat_log: Whether to apply log transform to IAT
    """
    
    def __init__(
        self,
        sequences: List[np.ndarray],
        labels: List[int],
        seq_len: int = 100,
        normalize: bool = True,
        pl_max: float = 1500.0,
        iat_log: bool = True,
    ):
        self.sequences = sequences
        self.labels = labels
        self.seq_len = seq_len
        self.normalize = normalize
        self.pl_max = pl_max
        self.iat_log = iat_log
        
        assert len(sequences) == len(labels), "Sequences and labels must have same length"
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        # Process sequence
        seq = self._process_sequence(seq)
        
        return seq, label
    
    def _process_sequence(self, seq: Union[np.ndarray, List]) -> torch.Tensor:
        """Process a single sequence: normalize, pad/truncate"""
        # Convert to numpy if needed
        if isinstance(seq, list):
            seq = np.array(seq, dtype=np.float32)
        else:
            seq = seq.astype(np.float32)
        
        # Handle different input formats
        if seq.ndim == 1:
            # Flat array, reshape to (L, 3)
            if len(seq) % 3 == 0:
                seq = seq.reshape(-1, 3)
            else:
                # Pad with zeros if needed
                pad_len = 3 - (len(seq) % 3)
                seq = np.concatenate([seq, np.zeros(pad_len)])
                seq = seq.reshape(-1, 3)
        
        # seq should now be (L, 3) with [PL, IAT, DIR]
        L = len(seq)
        
        # Normalize
        if self.normalize and L > 0:
            # PL: divide by MTU
            seq[:, 0] = seq[:, 0] / self.pl_max
            
            # IAT: log transform + normalize
            if self.iat_log:
                seq[:, 1] = np.log1p(np.abs(seq[:, 1]))  # log(1 + |IAT|)
                # Normalize to [0, 1] approximately
                seq[:, 1] = seq[:, 1] / 10.0  # log(1 + 20000ms) ≈ 10
            else:
                # Simple normalization
                seq[:, 1] = seq[:, 1] / 1000.0  # Assume max ~1s
            
            # DIR: already -1 or 1, normalize to 0 or 1
            seq[:, 2] = (seq[:, 2] + 1) / 2.0
        
        # Pad or truncate
        if L < self.seq_len:
            # Pad with zeros
            padding = np.zeros((self.seq_len - L, 3), dtype=np.float32)
            seq = np.concatenate([seq, padding], axis=0)
        elif L > self.seq_len:
            # Truncate (take first seq_len packets)
            seq = seq[:self.seq_len]
        
        return torch.from_numpy(seq)


class QMALADataset(Dataset):
    """
    Higher-level dataset that loads directly from Parquet files.
    
    Args:
        data_path: Path to Parquet file or directory
        label_encoder: Optional LabelEncoder (creates one if not provided)
        seq_len: Target sequence length
        feature_type: 'seq' for sequence features, 'stats' for statistics
        **kwargs: Additional arguments for QUICSequenceDataset
    """
    
    def __init__(
        self,
        data_path: Union[str, Path],
        label_encoder: Optional[LabelEncoder] = None,
        seq_len: int = 100,
        feature_type: str = 'seq',
        **kwargs
    ):
        self.data_path = Path(data_path)
        self.seq_len = seq_len
        self.feature_type = feature_type
        
        # Load data
        self.df = self._load_data()
        
        # Setup label encoder
        if label_encoder is not None:
            self.label_encoder = label_encoder
        else:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(self.df['label'].unique())
        
        # Encode labels
        self.labels = self._encode_labels()
        
        # Extract sequences
        self.sequences = self._extract_sequences()
        
        # Create underlying dataset
        self.dataset = QUICSequenceDataset(
            sequences=self.sequences,
            labels=self.labels,
            seq_len=seq_len,
            **kwargs
        )
    
    def _load_data(self) -> pd.DataFrame:
        """Load data from Parquet file"""
        if self.data_path.is_file():
            return pd.read_parquet(self.data_path)
        else:
            # Try to find seq file
            seq_file = self.data_path.parent / f"{self.data_path.stem}_seq.parquet"
            if seq_file.exists():
                return pd.read_parquet(seq_file)
            raise FileNotFoundError(f"Cannot find data file: {self.data_path}")
    
    def _encode_labels(self) -> List[int]:
        """Encode string labels to integers"""
        label_col = 'label' if 'label' in self.df.columns else 'APP'
        labels = self.df[label_col].values
        
        # Filter out unknown labels
        known_mask = np.isin(labels, self.label_encoder.classes_)
        if not known_mask.all():
            print(f"Warning: {(~known_mask).sum()} samples with unknown labels will be filtered")
            self.df = self.df[known_mask].reset_index(drop=True)
            labels = labels[known_mask]
        
        return self.label_encoder.transform(labels).tolist()
    
    def _extract_sequences(self) -> List[np.ndarray]:
        """Extract sequences from dataframe"""
        sequences = []
        
        if 'packet_series' in self.df.columns:
            # Direct sequence column
            for idx, seq in enumerate(self.df['packet_series']):
                try:
                    if isinstance(seq, str):
                        seq = json.loads(seq)
                    
                    # Handle different formats
                    if seq is None:
                        sequences.append(np.zeros((1, 3), dtype=np.float32))
                    elif isinstance(seq, np.ndarray):
                        # Check if it's an array of arrays (object dtype)
                        if seq.dtype == object or (seq.ndim == 1 and len(seq) > 0 and isinstance(seq[0], np.ndarray)):
                            # Array of arrays: [array([IAT, PL, DIR]), array([...]), ...]
                            # Stack them into a 2D array
                            arr = np.stack(seq, axis=0).astype(np.float32)
                            sequences.append(arr)
                        elif seq.ndim == 2:
                            # Already 2D array
                            sequences.append(seq.astype(np.float32))
                        elif seq.ndim == 1:
                            # 1D array, reshape to (L, 3)
                            if len(seq) % 3 == 0 and len(seq) > 0:
                                arr = seq.reshape(-1, 3).astype(np.float32)
                            else:
                                arr = np.zeros((1, 3), dtype=np.float32)
                            sequences.append(arr)
                        else:
                            sequences.append(np.zeros((1, 3), dtype=np.float32))
                    elif isinstance(seq, list):
                        if len(seq) == 0:
                            sequences.append(np.zeros((1, 3), dtype=np.float32))
                        # Check if it's a list of arrays
                        elif isinstance(seq[0], np.ndarray):
                            arr = np.stack(seq, axis=0).astype(np.float32)
                            sequences.append(arr)
                        # Check if it's [[PL, IAT, DIR], ...] or [[PLs], [IATs], [DIRs]]
                        elif isinstance(seq[0], (list, tuple)):
                            if len(seq) == 3 and all(isinstance(x, (list, tuple)) and len(x) > 3 for x in seq):
                                # Format: [[PLs], [IATs], [DIRs]] - 3 separate lists
                                pls, iats, dirs = seq[0], seq[1], seq[2]
                                L = min(len(pls), len(iats), len(dirs))
                                if L > 0:
                                    arr = np.zeros((L, 3), dtype=np.float32)
                                    arr[:, 0] = pls[:L]
                                    arr[:, 1] = iats[:L]
                                    arr[:, 2] = dirs[:L]
                                    sequences.append(arr)
                                else:
                                    sequences.append(np.zeros((1, 3), dtype=np.float32))
                            else:
                                # Format: [[PL, IAT, DIR], [PL, IAT, DIR], ...] - list of tuples
                                arr = np.array(seq, dtype=np.float32)
                                if arr.ndim == 1:
                                    arr = arr.reshape(-1, 3) if len(arr) % 3 == 0 else np.zeros((1, 3), dtype=np.float32)
                                sequences.append(arr)
                        else:
                            # Flat list [PL, IAT, DIR, PL, IAT, DIR, ...]
                            arr = np.array(seq, dtype=np.float32)
                            if len(arr) % 3 == 0 and len(arr) > 0:
                                arr = arr.reshape(-1, 3)
                            else:
                                arr = np.zeros((1, 3), dtype=np.float32)
                            sequences.append(arr)
                    else:
                        sequences.append(np.zeros((1, 3), dtype=np.float32))
                except Exception as e:
                    print(f"Warning: Failed to parse sequence at index {idx}: {e}")
                    sequences.append(np.zeros((1, 3), dtype=np.float32))
                    
        elif 'PPI' in self.df.columns:
            # PPI format: [[IATs], [DIRs], [PLs]] or [[inter-packet times], [directions], [sizes]]
            for idx, ppi in enumerate(self.df['PPI']):
                try:
                    if isinstance(ppi, str):
                        ppi = json.loads(ppi)
                    
                    if ppi is None or not isinstance(ppi, list) or len(ppi) == 0:
                        sequences.append(np.zeros((1, 3), dtype=np.float32))
                    elif len(ppi) == 3 and all(isinstance(x, list) for x in ppi):
                        # Standard PPI format: [[times], [directions], [sizes]]
                        times, dirs, sizes = ppi
                        L = min(len(times), len(dirs), len(sizes))
                        if L > 0:
                            seq = np.zeros((L, 3), dtype=np.float32)
                            seq[:, 0] = sizes[:L]   # PL (packet length/size)
                            seq[:, 1] = times[:L]   # IAT (inter-arrival time)
                            seq[:, 2] = dirs[:L]    # DIR (direction)
                            sequences.append(seq)
                        else:
                            sequences.append(np.zeros((1, 3), dtype=np.float32))
                    else:
                        sequences.append(np.zeros((1, 3), dtype=np.float32))
                except Exception as e:
                    print(f"Warning: Failed to parse PPI at index {idx}: {e}")
                    sequences.append(np.zeros((1, 3), dtype=np.float32))
        else:
            # Try to construct from individual columns
            raise ValueError("Cannot find sequence data in DataFrame. "
                           "Expected 'packet_series' or 'PPI' column.")
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.dataset)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.dataset[idx]
    
    @property
    def n_classes(self) -> int:
        return len(self.label_encoder.classes_)
    
    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced data"""
        class_counts = Counter(self.labels)
        total = len(self.labels)
        n_classes = self.n_classes
        
        weights = torch.zeros(n_classes)
        for c, count in class_counts.items():
            weights[c] = total / (n_classes * count)
        
        return weights
    
    def get_sample_weights(self) -> torch.Tensor:
        """Get per-sample weights for WeightedRandomSampler"""
        class_weights = self.get_class_weights()
        sample_weights = torch.tensor([class_weights[label] for label in self.labels])
        return sample_weights


def preprocess_sequence(
    ppi_data: Union[List, str],
    seq_len: int = 100,
    normalize: bool = True,
    pl_max: float = 1500.0,
) -> torch.Tensor:
    """
    Preprocess a single PPI sequence for inference.
    
    Args:
        ppi_data: PPI data as list [[IATs], [DIRs], [PLs]] or JSON string
        seq_len: Target sequence length
        normalize: Whether to normalize
        pl_max: Max packet length for normalization
    
    Returns:
        Processed sequence tensor (seq_len, 3)
    """
    if isinstance(ppi_data, str):
        ppi_data = json.loads(ppi_data)
    
    if len(ppi_data) == 3:
        iats, dirs, pls = ppi_data
        L = min(len(iats), len(dirs), len(pls))
        seq = np.zeros((L, 3), dtype=np.float32)
        seq[:, 0] = pls[:L]
        seq[:, 1] = iats[:L]
        seq[:, 2] = dirs[:L]
    else:
        seq = np.zeros((1, 3), dtype=np.float32)
    
    # Normalize
    if normalize and len(seq) > 0:
        seq[:, 0] = seq[:, 0] / pl_max
        seq[:, 1] = np.log1p(np.abs(seq[:, 1])) / 10.0
        seq[:, 2] = (seq[:, 2] + 1) / 2.0
    
    # Pad or truncate
    L = len(seq)
    if L < seq_len:
        padding = np.zeros((seq_len - L, 3), dtype=np.float32)
        seq = np.concatenate([seq, padding], axis=0)
    elif L > seq_len:
        seq = seq[:seq_len]
    
    return torch.from_numpy(seq)


def load_cesnet_quic_data(
    data_dir: Union[str, Path],
    split: str = 'train',
    week: Optional[int] = None,
    label_encoder: Optional[LabelEncoder] = None,
    seq_len: int = 100,
) -> Tuple[QMALADataset, LabelEncoder]:
    """
    Load CESNET-QUIC22 data for Q-MALA.
    
    Args:
        data_dir: Directory containing preprocessed data
        split: 'train', 'test', or 'adapt'
        week: Week number (1-4), None for genesis
        label_encoder: Optional pre-fitted LabelEncoder
        seq_len: Target sequence length
    
    Returns:
        (dataset, label_encoder)
    """
    data_dir = Path(data_dir)
    
    # Determine file name
    if week is None or split == 'train':
        file_name = 'train_genesis_seq.parquet'
    else:
        file_name = f'{split}_week{week}_seq.parquet'
    
    file_path = data_dir / file_name
    
    if not file_path.exists():
        # Try alternative naming
        alt_name = file_name.replace('_seq', '')
        file_path = data_dir / alt_name
    
    if not file_path.exists():
        raise FileNotFoundError(f"Cannot find data file: {file_path}")
    
    dataset = QMALADataset(
        data_path=file_path,
        label_encoder=label_encoder,
        seq_len=seq_len,
    )
    
    return dataset, dataset.label_encoder


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 64,
    shuffle: bool = True,
    num_workers: int = 4,
    use_weighted_sampling: bool = False,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """
    Create DataLoader with optional weighted sampling.
    
    Args:
        dataset: Dataset to load from
        batch_size: Batch size
        shuffle: Whether to shuffle (ignored if weighted sampling)
        num_workers: Number of worker processes
        use_weighted_sampling: Use WeightedRandomSampler for class balance
        pin_memory: Pin memory for faster GPU transfer
        drop_last: Drop last incomplete batch
    
    Returns:
        DataLoader instance
    """
    sampler = None
    
    if use_weighted_sampling and hasattr(dataset, 'get_sample_weights'):
        weights = dataset.get_sample_weights()
        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(weights),
            replacement=True
        )
        shuffle = False  # Sampler handles shuffling
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def build_global_label_encoder(
    data_dir: Union[str, Path],
    weeks: List[int] = [1, 2, 3, 4],
) -> LabelEncoder:
    """
    Build a global LabelEncoder covering all weeks.
    
    Args:
        data_dir: Directory containing preprocessed data
        weeks: List of weeks to include
    
    Returns:
        Fitted LabelEncoder
    """
    data_dir = Path(data_dir)
    all_labels = set()
    
    # Genesis
    genesis_files = list(data_dir.glob('train_genesis*.parquet'))
    for f in genesis_files:
        try:
            df = pd.read_parquet(f)
            label_col = 'label' if 'label' in df.columns else 'APP'
            all_labels.update(df[label_col].unique())
        except Exception as e:
            print(f"Warning: Failed to read {f}: {e}")
    
    # Weekly data
    for week in weeks:
        for prefix in ['test_week', 'adapt_week']:
            files = list(data_dir.glob(f'{prefix}{week}*.parquet'))
            for f in files:
                try:
                    df = pd.read_parquet(f)
                    label_col = 'label' if 'label' in df.columns else 'APP'
                    all_labels.update(df[label_col].unique())
                except Exception as e:
                    print(f"Warning: Failed to read {f}: {e}")
    
    label_encoder = LabelEncoder()
    label_encoder.fit(sorted(list(all_labels)))
    
    print(f"Global LabelEncoder: {len(label_encoder.classes_)} classes")
    
    return label_encoder

