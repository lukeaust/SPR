"""PyG dataset adapter used only for the BPIC 2017 offer-log extension.

The upstream PGTNet release does not provide a BPIC 2017 dataset class. This
adapter implements only the raw-pickle to PyG conversion performed by the
upstream ablation dataset classes. Graph construction and features remain the
responsibility of the vendored PGTNet converter.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import torch
from torch_geometric.data import Data, InMemoryDataset
from tqdm import tqdm


class EVENTBPIC17ABLATION(InMemoryDataset):
    """Load locally generated BPIC 2017 offer-prefix graph pickles."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ) -> None:
        self.name = "EVENTBPIC17ABLATION"
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(
            Path(self.processed_dir) / f"{split}.pt", weights_only=False
        )

    @property
    def raw_file_names(self) -> list[str]:
        return ["train.pickle", "val.pickle", "test.pickle"]

    @property
    def processed_file_names(self) -> list[str]:
        return ["train.pt", "val.pt", "test.pt"]

    def download(self) -> None:
        raise FileNotFoundError(
            "BPIC 2017 has no upstream PGTNet archive; run the SPR data "
            "preparation stage to create aligned raw graph pickles."
        )

    def process(self) -> None:
        for split in ("train", "val", "test"):
            with (Path(self.raw_dir) / f"{split}.pickle").open("rb") as handle:
                graphs = pickle.load(handle)
            data_list = []
            for graph in tqdm(graphs, desc=f"Processing {split} dataset"):
                data = Data(
                    x=graph.x,
                    edge_index=graph.edge_index,
                    edge_attr=graph.edge_attr,
                    y=graph.y,
                    cid=graph.cid,
                    pl=graph.pl,
                )
                if self.pre_filter is not None and not self.pre_filter(data):
                    continue
                if self.pre_transform is not None:
                    data = self.pre_transform(data)
                data_list.append(data)
            torch.save(
                self.collate(data_list), Path(self.processed_dir) / f"{split}.pt"
            )
