import argparse
import importlib.util
import json
import pickle
import shutil
import sys
from pathlib import Path

import pandas as pd
import pm4py
from pm4py.objects.log.importer.xes import importer as xes_importer


def load_pgtnet_converter(pgt_root: Path, converter_script: Path | None):
    sys.path.insert(0, str(pgt_root))
    if converter_script is None:
        from GTconvertor import (
            case_full_func,
            get_global_stat_func,
            graph_conversion_func,
            read_user_inputs,
        )
    else:
        spec = importlib.util.spec_from_file_location("pgtnet_converter", converter_script)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load converter script: {converter_script}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        case_full_func = module.case_full_func
        get_global_stat_func = module.get_global_stat_func
        graph_conversion_func = module.graph_conversion_func
        read_user_inputs = module.read_user_inputs
    from PGTNetutils import eventlog_class_provider

    return {
        "case_full_func": case_full_func,
        "eventlog_class_provider": eventlog_class_provider,
        "get_global_stat_func": get_global_stat_func,
        "graph_conversion_func": graph_conversion_func,
        "read_user_inputs": read_user_inputs,
    }


def compute_spr_case_split(processed_pkl: Path):
    df = pd.read_pickle(processed_pkl)
    case_ids = sorted(df["case_id"].astype(str).unique())
    train_size = int(0.7 * len(case_ids))
    val_size = int(0.15 * len(case_ids))
    train_cases = case_ids[:train_size]
    val_cases = case_ids[train_size : train_size + val_size]
    test_cases = case_ids[train_size + val_size :]
    return df, train_cases, val_cases, test_cases


def filter_log_by_cases(event_df: pd.DataFrame, case_ids):
    filtered_df = pm4py.filter_trace_attribute_values(
        event_df,
        "case:concept:name",
        list(case_ids),
        case_id_key="case:concept:name",
    )
    return filtered_df, pm4py.convert_to_event_log(filtered_df)


def case_start_end_duration(log):
    starts, ends, durations = [], [], []
    for trace in log:
        if len(trace) == 0:
            continue
        start = trace[0].get("time:timestamp")
        end = trace[len(trace) - 1].get("time:timestamp")
        starts.append(start)
        ends.append(end)
        durations.append((end - start).total_seconds() / 3600 / 24)
    return starts, ends, durations


def main():
    parser = argparse.ArgumentParser(
        description="Create PGTNet graph pickles with the same case split used by SPR."
    )
    parser.add_argument("--dataset_name", default="helpdesk")
    parser.add_argument("--processed_pkl", required=True)
    parser.add_argument("--raw_xes", required=True)
    parser.add_argument("--pgt_root", required=True)
    parser.add_argument("--graphgps_root", required=True)
    parser.add_argument("--conversion_config", required=True)
    parser.add_argument("--converter_script", default=None)
    parser.add_argument("--graph_class_name", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    processed_pkl = Path(args.processed_pkl).resolve()
    raw_xes = Path(args.raw_xes).resolve()
    pgt_root = Path(args.pgt_root).resolve()
    graphgps_root = Path(args.graphgps_root).resolve()
    conversion_config = Path(args.conversion_config).resolve()
    converter_script = Path(args.converter_script).resolve() if args.converter_script else None

    converter = load_pgtnet_converter(pgt_root, converter_script)
    user_inputs = converter["read_user_inputs"](conversion_config)
    config_dataset_name = Path(user_inputs["dataset_name"]).stem
    graph_class_name = args.graph_class_name or converter["eventlog_class_provider"](config_dataset_name)
    if graph_class_name is None:
        raise ValueError(f"No PGTNet dataset class for {config_dataset_name}")

    _, train_cases, val_cases, test_cases = compute_spr_case_split(processed_pkl)
    all_split_cases = set(train_cases) | set(val_cases) | set(test_cases)

    graph_dataset_root = graphgps_root / "datasets" / graph_class_name
    raw_dir = graph_dataset_root / "raw"
    processed_dir = graph_dataset_root / "processed"
    if raw_dir.exists() and not args.overwrite:
        raise FileExistsError(f"{raw_dir} exists. Use --overwrite to replace it.")
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading XES: {raw_xes}")
    full_log = xes_importer.apply(str(raw_xes))
    event_df = pm4py.read_xes(str(raw_xes))
    event_df["case:concept:name"] = event_df["case:concept:name"].astype(str)
    xes_cases = set(event_df["case:concept:name"].unique())
    missing_cases = sorted(all_split_cases - xes_cases)
    if missing_cases:
        raise ValueError(f"{len(missing_cases)} split cases are absent from XES. First: {missing_cases[:5]}")

    train_df, train_log = filter_log_by_cases(event_df, train_cases)
    val_df, val_log = filter_log_by_cases(event_df, val_cases)
    test_df, test_log = filter_log_by_cases(event_df, test_cases)
    train_val_df, train_val_log = filter_log_by_cases(event_df, train_cases + val_cases)

    _, _, train_val_durations = case_start_end_duration(train_val_log)
    max_time_norm = max(train_val_durations)
    full_starts, full_ends, _ = case_start_end_duration(full_log)
    sorted_start_dates = sorted(full_starts)
    sorted_end_dates = sorted(full_ends)

    case_attributes_full, case_num_full = converter["case_full_func"](
        user_inputs.get("case_attributes", []),
        user_inputs.get("case_num_att", []),
    )

    node_class_dict, max_case_df, max_active_cases, min_num_list, max_num_list, event_min_num_list, event_max_num_list, attribute_encoder_list, case_encoder_list, node_dim, edge_dim, avg_num_list, event_avg_num_list = converter["get_global_stat_func"](
        train_val_log,
        train_val_df,
        case_num_full,
        user_inputs.get("event_num_att", []),
        user_inputs.get("event_attributes", []),
        case_attributes_full,
        event_df,
        full_log,
    )

    split_specs = [
        ("train", train_log),
        ("val", val_log),
        ("test", test_log),
    ]
    split_counts = {}
    removed_cases_by_split = {}
    for split_name, split_log in split_specs:
        removed_cases, idx, data_list = converter["graph_conversion_func"](
            split_log,
            [],
            0,
            [],
            user_inputs.get("case_attributes", []),
            case_encoder_list,
            user_inputs.get("case_num_att", []),
            min_num_list,
            max_num_list,
            user_inputs.get("event_attributes", []),
            user_inputs.get("event_num_att", []),
            user_inputs.get("target_normalization", True),
            max_time_norm,
            node_class_dict,
            edge_dim,
            max_case_df,
            sorted_start_dates,
            sorted_end_dates,
            max_active_cases,
            attribute_encoder_list,
            event_min_num_list,
            event_max_num_list,
            avg_num_list,
            event_avg_num_list,
        )
        with open(raw_dir / f"{split_name}.pickle", "wb") as f:
            pickle.dump(data_list, f)
        split_counts[split_name] = len(data_list)
        removed_cases_by_split[split_name] = removed_cases

    metadata = {
        "dataset_name": args.dataset_name,
        "graph_class_name": graph_class_name,
        "source_processed_pkl": str(processed_pkl),
        "source_raw_xes": str(raw_xes),
        "conversion_config": str(conversion_config),
        "converter_script": str(converter_script) if converter_script else str(pgt_root / "GTconvertor.py"),
        "split_protocol": "SPR paper protocol: sorted case_id, 70/15/15",
        "train_cases": len(train_cases),
        "val_cases": len(val_cases),
        "test_cases": len(test_cases),
        "train_prefix_graphs": split_counts["train"],
        "val_prefix_graphs": split_counts["val"],
        "test_prefix_graphs": split_counts["test"],
        "prefix_policy": "PGTNet graph conversion, prefix lengths >= 2",
        "target_normalization": user_inputs.get("target_normalization", True),
        "normalization_factor_days": max_time_norm,
        "node_dim": node_dim,
        "edge_dim": edge_dim,
        "max_case_df": max_case_df,
        "max_active_cases": max_active_cases,
        "removed_cases_by_split": removed_cases_by_split,
    }
    with open(graph_dataset_root / f"{args.dataset_name}_aligned_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
