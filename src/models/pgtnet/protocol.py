"""Single source of truth for the aligned PGTNet release experiment."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PGTNetDatasetSpec:
    key: str
    title: str
    processed_name: str
    xes_name: str
    graph_class: str
    conversion_config: str
    training_config: str
    implementation_scope: str
    upstream_supported: bool

    @property
    def aligned_dataset_name(self) -> str:
        return f"{self.key}_ablation_aligned"

    @property
    def metadata_name(self) -> str:
        return f"{self.aligned_dataset_name}_aligned_metadata.json"

    @property
    def run_name(self) -> str:
        return self.training_config.removesuffix(".yaml")


UPSTREAM_ALIGNED_SCOPE = (
    "upstream-supported dataset; SPR-aligned split and 50-epoch budget"
)

PGTNET_DATASETS = (
    PGTNetDatasetSpec(
        key="bpic2012",
        title="BPIC 2012",
        processed_name="bpic2012",
        xes_name="BPI_Challenge_2012.xes",
        graph_class="EVENTBPIC12ABLATION",
        conversion_config="bpic2012_conversion.yaml",
        training_config="bpic2012-aligned-pgtnet-ablation-50ep.yaml",
        implementation_scope=UPSTREAM_ALIGNED_SCOPE,
        upstream_supported=True,
    ),
    PGTNetDatasetSpec(
        key="helpdesk",
        title="Helpdesk",
        processed_name="helpdesk",
        xes_name="Helpdesk.xes",
        graph_class="EVENTHelpDeskABLATION",
        conversion_config="helpdesk_conversion.yaml",
        training_config="helpdesk-aligned-pgtnet-ablation-50ep.yaml",
        implementation_scope=UPSTREAM_ALIGNED_SCOPE,
        upstream_supported=True,
    ),
    PGTNetDatasetSpec(
        key="bpic2017",
        title="BPIC 2017",
        processed_name="bpic2017",
        xes_name="BPIC2017Offers.xes",
        graph_class="EVENTBPIC17ABLATION",
        conversion_config="bpic2017_conversion.yaml",
        training_config="bpic2017-aligned-pgtnet-ablation-50ep.yaml",
        implementation_scope=(
            "SPR local offer-log adapter; absent from upstream PGTNet"
        ),
        upstream_supported=False,
    ),
    PGTNetDatasetSpec(
        key="sepsis_cases",
        title="Sepsis Cases",
        processed_name="sepsis_cases",
        xes_name="sepsis_cases.xes",
        graph_class="EVENTSepsisABLATION",
        conversion_config="sepsis_cases_conversion.yaml",
        training_config="sepsis-aligned-pgtnet-ablation-50ep.yaml",
        implementation_scope=UPSTREAM_ALIGNED_SCOPE,
        upstream_supported=True,
    ),
)

PGTNET_SEEDS = (42, 123, 456)
PGTNET_EPOCHS = 50
UPSTREAM_PGTNET_REFERENCE_COMMIT = "17ab9be0d04d10b00469ca613c4a821e7ce9c7c6"
