
import os
import sys
import argparse
import json
if __package__ is None or __package__ == "":
    sys.path.append(os.path.dirname(__file__))
from datetime import datetime

from src.train import train, expand_representations, REPRESENTATION_CHOICES, JM_DESIGN_CHOICES, BATCHING_REPRESENTATIONS
from src.utils import open_dashboard


def _resolve_representations(values):
    """Expand 'all' (oo, om, ojm) and 'batching' (ojmb_node, ojmb_edge, ojmb_base) and
    de-duplicate, preserving order."""
    return expand_representations(values)


def parse_args():
    parser = argparse.ArgumentParser(
        description="BOPO for FJSP — single entry point for training, testing and Optuna tuning."
    )
    parser.add_argument(
        "--mode",
        default="train",
        choices=["train", "test", "train_test","optuna"],
        help="Mode to run: 'train' (BOPO training), 'test' (evaluate saved models in --models-file "
             "against --source-folder/--folders), 'optuna' (hyperparameter tuning per representation).",
    )
    parser.add_argument(
        "--run-name",
        default="train_run",
        help="Base name for the run's output folder inside results/. In train/optuna mode with "
             "more than one --representation, each run is named '<run-name>_<representation>' so "
             "they don't overwrite each other.",
    )
    parser.add_argument(
        "--representation",
        nargs="+",
        default=["oo"],
        choices=list(REPRESENTATION_CHOICES),
        help="Graph representation(s) to use: oo (operation-only), om (operation-machine), "
             "ojm (operation-job-machine), and for the FJSP with parallel batching (trained on "
             "batching instances, validated on data/batching): ojmb_node (ojm + family node), "
             "ojmb_edge (ojm + operation-operation batch edge) and ojmb_base (plain ojm graph, "
             "the comparison baseline). 'all' runs oo, om and ojm; 'batching' runs the three "
             "batching ones. Pass several values, or a group name, to run every "
             "representation in one invocation. Used by train and optuna modes; test mode "
             "evaluates whichever models are listed in --models-file regardless of this flag.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=350,
        help="[train] Number of BOPO training steps. [optuna] Training steps per trial.",
    )
    parser.add_argument(
        "--gnn-type",
        default="gat",
        choices=["gat", "gin", "transformer"],
        help="[train] GNN backbone used by the actor: 'gat' (GATv2Conv, attention-based), "
             "'gin' (GINEConv, sum-aggregation with edge features) or 'transformer' "
             "(TransformerConv, multi-head query/key/value attention with edge features).",
    )
    parser.add_argument(
        "--jm-design",
        default="auto",
        choices=list(JM_DESIGN_CHOICES),
        help="[train/optuna] Job-machine action edges of the ojm-based representations: 'auto' "
             "(default: 'edges' for ojm and the batching ones, 'baseline' for oo/om), 'baseline' "
             "(features written once when the edge is created), 'edges' (rebuilt after every "
             "decision with one fixed layout) or 'attn' ('edges' + attention scorer).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="[train] Train every representation once per seed (run name suffix _s<seed>). "
             "Default: a single run without a fixed seed.",
    )
    test_group = parser.add_argument_group("test mode")
    test_group.add_argument("--models-file", default="models/model_params.json",
                             help="[test] Path to model_params.json.")
    test_group.add_argument("--source-folder", default="val",
                             help="[test] Base folder containing test subfolders "
                                  "(e.g. val, data/test, data/benchmarks).")
    test_group.add_argument("--folders", default="instances",
                             help="[test] Comma-separated subfolder names inside --source-folder.")
    test_group.add_argument("--output-dir", default="results",
                             help="[test] Folder where result JSON files are written.")
    test_group.add_argument("--output-prefix", default="results",
                             help="[test] Prefix used in output file names.")
    test_group.add_argument("--workers", type=int, default=0,
                             help="[test] Parallel workers. 0 means one worker per model.")

    optuna_group = parser.add_argument_group("optuna mode")
    optuna_group.add_argument("--trials", type=int, default=30,
                               help="[optuna] Number of trials per representation.")
    optuna_group.add_argument("--validation-freq", type=int, default=10,
                               help="[optuna] Validation frequency in episodes.")
    optuna_group.add_argument("--validation-size", type=int, default=30,
                               help="[optuna] Size of EACH split (validation and test) the first "
                                    "time they're generated; ignored afterwards so every trial "
                                    "stays comparable (see --rebuild-validation-set).")
    optuna_group.add_argument("--rebuild-validation-set", action="store_true",
                               help="[optuna] Force-regenerate the fixed validation/test split "
                                    "at --validation-size. Only do this deliberately - it makes "
                                    "prior runs/trials incomparable to ones made after a rebuild.")
    optuna_group.add_argument("--sampler-seed", type=int, default=42, 
                               help="[optuna] Seed for the Optuna TPE sampler.")
    optuna_group.add_argument("--storage", default=None,
                               help="[optuna] Optuna storage URL, e.g. sqlite:///optuna.db, or a bare "
                                    "file path (e.g. optuna.db) which is auto-converted to a SQLite URL "
                                    "(recommended: allows resuming interrupted studies).")
    optuna_group.add_argument("--timeout", type=int, default=None,
                               help="[optuna] Optional timeout (seconds) per representation study.")
    optuna_group.add_argument("--smoke", action="store_true",
                               help="[optuna] Quick end-to-end smoke-test mode.")

    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Do not auto-launch/open the results dashboard when the run finishes.",
    )

    return parser.parse_args()


CANDIDATE_PARAMS = os.path.join("candidate_models", "model_params.json")

def load_candidates():
    try:
        with open(CANDIDATE_PARAMS, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return []
    
def run_train(args):
    reps = _resolve_representations(args.representation)
    seeds = args.seeds if args.seeds else [None]
    multi = len(reps) > 1
    trained = []
    for seed in seeds:
        for rep in reps:
            run_name = f"{args.run_name}_{rep}" if multi else args.run_name
            if seed is not None:
                run_name += f"_s{seed}"
            print(f"[MAIN] Training representation={rep} | seed={seed} | run_name={run_name} | gnn_type={args.gnn_type}")
            summary = train(run_name=run_name, representation=rep, max_episodes=args.max_episodes,
                            gnn_type=args.gnn_type, jm_design=args.jm_design, seed=seed)
            trained.append((run_name, rep, summary))
    return trained


def _candidate_entry(model_path):
    """The candidate_models/model_params.json entry of the checkpoint this run saved (read from
    the run's own summary, so a parallel run appending to the shared file cannot be picked up)."""
    name = os.path.basename(model_path)
    matches = [m for m in load_candidates() if m["name"] == name]
    return matches[-1] if matches else None


# --source-folder/--folders defaults: val/instances is the validation set the best checkpoint is
# selected on (src/utils/validation_utils.py), so testing on it would be optimistically biased
DEFAULT_TEST_SOURCE = ("val", "instances")


def _check_train_test_folders(args):
    if (args.source_folder, args.folders) == DEFAULT_TEST_SOURCE:
        raise SystemExit(
            "[MAIN] train_test: --source-folder/--folders default to val/instances, the validation "
            "instances the best checkpoint is selected on. Pass a held-out folder instead (e.g. a "
            "benchmark folder for FJSP, a folder of batching .json instances for ojmb_*). "
            "train() already writes the held-out split's gaps to <run_dir>/test_metrics.json.")
    reps = _resolve_representations(args.representation)
    batching = [r for r in reps if r in BATCHING_REPRESENTATIONS]
    if batching:
        has_json = any(f.lower().endswith(".json")
                       for sub in args.folders.split(",") if sub.strip()
                       for f in (os.listdir(os.path.join(args.source_folder, sub.strip()))
                                 if os.path.isdir(os.path.join(args.source_folder, sub.strip())) else []))
        if not has_json:
            raise SystemExit(f"[MAIN] train_test: {batching} only run on batching (.json) instances, "
                             f"and {args.source_folder}/{{{args.folders}}} has none - test.py would skip "
                             "every file and report nothing.")

def run_test(args):
    import test as test_cli  # sibling test.py, resolved via this script's own directory on sys.path
    test_cli.run_tests(
        run_name=args.run_name,
        models_file=args.models_file,
        source_folder=args.source_folder,
        folders=args.folders,
        output_dir=args.output_dir,
        output_prefix=args.output_prefix,
        workers=args.workers,
    )

def run_train_test(args):
    _check_train_test_folders(args)  # before training, so a bad test setup fails in seconds, not hours
    trained = run_train(args)
    for run_name, rep, summary in trained:
        path = (summary or {}).get("best_model_path")
        best = _candidate_entry(path) if path else None
        if best is None:
            print(f"[MAIN] {run_name}: no checkpoint improved validation - skipping test.")
            continue

        models_file = os.path.join("candidate_models", f"_train_test_{run_name}.json")
        with open(models_file, "w") as f:
            json.dump([best], f)
        test_args = argparse.Namespace(**vars(args))
        test_args.run_name = f"{run_name}_test"
        test_args.models_file = models_file
        print(f"[MAIN] Testing {run_name} best checkpoint {best['name']} -> run_name={test_args.run_name}")
        try:
            run_test(test_args)
        finally:
            os.remove(models_file)

def run_optuna(args):
    import param as param_cli  # sibling param.py
    reps = _resolve_representations(args.representation)
    optuna_args = argparse.Namespace(
        trials=args.trials,
        max_episodes=args.max_episodes,
        validation_freq=args.validation_freq,
        validation_size=args.validation_size,
        rebuild_validation_set=args.rebuild_validation_set,
        sampler_seed=args.sampler_seed,
        storage=args.storage,
        timeout=args.timeout,
        smoke=args.smoke,
        representations=reps,
        gnn_type=args.gnn_type,
        jm_design=args.jm_design,
    )
    param_cli.run_tuning(optuna_args)



_DISPATCH = {"train": run_train, "test": run_test, "train_test": run_train_test, "optuna": run_optuna}


if __name__ == "__main__":
    args = parse_args()
    print("=" * 60)
    print(f"[MAIN] Run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[MAIN] mode={args.mode}")
    print(f"[MAIN] run_name={args.run_name}")
    if args.mode in ("train", "train_test","optuna"):
        print(f"[MAIN] representation(s)={_resolve_representations(args.representation)}")
        print(f"[MAIN] gnn_type={args.gnn_type}")
    print("=" * 60)

    _DISPATCH[args.mode](args)

    print(f"[MAIN] Run finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    if not args.no_dashboard:
        open_dashboard()
