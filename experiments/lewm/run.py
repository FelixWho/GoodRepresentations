"""Two-Room, Push-T and OGBench Cube experiments with the LeWM trainer and planner."""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parents[1] / "third_party" / "lewm"


def config(stage, name, *, training_dataset="tworoom"):
    from hydra import compose, initialize_config_dir

    with initialize_config_dir(version_base=None, config_dir=str(UPSTREAM / "config" / stage)):
        if stage == "train":
            data = "ogb" if training_dataset == "cube" else training_dataset
            overrides = [f"data={data}", "data.dataset.num_steps=4",
                         "trainer.max_epochs=10", "trainer.devices=1", "loss.sigreg.weight=0.1"]
            if training_dataset == "tworoom":
                overrides.append("history_size=1")
        else:
            overrides = ["solver.n_steps=10"] if name in ("tworoom", "cube") else []
        return compose(config_name=name, overrides=overrides)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["tworoom", "pusht", "cube"])
    parser.add_argument("--regularizer", choices=["sigreg", "custom"], default="sigreg")
    parser.add_argument("--loss", help="Dotted path to a custom function accepting [batch, dim]")
    parser.add_argument("--loss-kwargs", type=json.loads, default={})
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--stage", choices=["all", "train", "plan", "diagnostics"], default="all")
    args = parser.parse_args()
    if args.stage == "diagnostics" and args.dataset != "tworoom":
        parser.error("The action-pair and effective-rank diagnostics currently require Two-Room.")
    training = args.stage in ("all", "train")
    if args.regularizer == "custom" and training and not args.loss:
        parser.error("--regularizer custom requires --loss when training")
    if args.regularizer == "sigreg" and (args.loss or args.loss_kwargs):
        parser.error("--loss and --loss-kwargs apply only to --regularizer custom")
    if not isinstance(args.loss_kwargs, dict):
        parser.error("--loss-kwargs must be a JSON object")

    # Upstream Hydra configs and model checkpoints import jepa and module by name.
    sys.path.insert(0, str(UPSTREAM))
    import stable_pretraining  # registers the upstream config resolvers
    import stable_worldmodel as swm
    from omegaconf import open_dict

    run_dir = args.output.resolve() / args.dataset / args.regularizer / f"seed-{args.seed}"
    checkpoint = run_dir / "weights_epoch_10.pt"
    if training:
        from third_party.lewm import train

        cfg = config("train", "lewm", training_dataset=args.dataset)
        data_dir = swm.data.get_cache_dir(os.environ.get("LOCAL_DATASET_DIR"), sub_folder="datasets")
        data_file = data_dir / cfg.data.dataset.name
        if not data_file.is_file():
            parser.error(f"Missing training data: {data_file}. See experiments/lewm/README.md for setup.")
        cfg.seed = args.seed
        cfg.subdir = cfg.output_model_name = str(run_dir)
        if args.regularizer == "custom":
            with open_dict(cfg.loss):
                cfg.loss.custom = {
                    "_target_": "experiments.lewm.loss.PerTimeStep",
                    "function": {"_target_": args.loss, "_partial_": True, **args.loss_kwargs},
                }
        try:
            run_dir.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"Training output already exists: {run_dir}. Use an evaluation stage or a fresh --output.")
        with open_dict(cfg.trainer):
            cfg.trainer.default_root_dir = str(run_dir)
        train.run.__wrapped__(cfg)

    if args.stage != "train":
        if not checkpoint.is_file():
            parser.error(f"Missing checkpoint: {checkpoint}")
        from third_party.lewm import eval as planning

        cfg = config("eval", args.dataset)
        cfg.policy = str(checkpoint)
        cfg.cache_dir = os.environ.get("LOCAL_DATASET_DIR") or str(swm.data.get_cache_dir())
        if args.stage in ("plan", "all"):
            planning.run.__wrapped__(cfg)
        if args.dataset == "tworoom" and args.stage in ("diagnostics", "all"):
            from .diagnostics import evaluate

            evaluate(checkpoint, cfg, run_dir)
    print(run_dir)


if __name__ == "__main__":
    main()
