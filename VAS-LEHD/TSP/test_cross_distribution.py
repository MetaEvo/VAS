import argparse
import logging
import os
import sys

ORIG_CWD = os.getcwd()
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)

def _resolve_path(p):
    if p is None:
        return None
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(ORIG_CWD, p))
sys.path.insert(0, "..")

from utils.utils import create_logger
from TSPTester import TSPTester as Tester


DEFAULT_CHECKPOINT = os.path.normpath(os.path.join(BASE_DIR, "..", "..", "checkpoints", "lehd", "vas_lehd_tsp100.pt"))


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VAS-LEHD on out-of-distribution (OOD) TSP datasets.")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing OOD TSP datasets named <dist><scale>.txt (e.g., cluster200.txt).")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help="Path to VAS-LEHD TSP checkpoint.")
    parser.add_argument("--distributions", nargs="+", default=["cluster", "explosion", "implosion"],
                        help="Distribution names to evaluate.")
    parser.add_argument("--scales", nargs="+", type=int, default=[200, 500, 1000],
                        help="Problem sizes to evaluate.")
    parser.add_argument("--test_episodes", type=int, default=128, help="Instances per dataset.")
    parser.add_argument("--test_batch_size", type=int, default=128, help="Evaluation batch size.")
    parser.add_argument("--rrc_budget", type=int, default=0, help="RRC iterations (0 = Greedy).")
    parser.add_argument("--rrc_range", type=int, default=100, help="Maximum sub-tour length for RRC.")
    parser.add_argument("--image_resolution", type=int, default=224, help="Field image resolution P.")
    parser.add_argument("--vision_backbone", type=str, default="microsoft/swin-tiny-patch4-window7-224",
                        help="HuggingFace model name or local path for frozen Swin-T backbone.")
    parser.add_argument("--cuda_device_num", type=int, default=0, help="CUDA device index.")
    parser.add_argument("--no_cuda", action="store_true", help="Disable CUDA and run on CPU.")
    return parser.parse_args()


def main():
    args = parse_args()
    create_logger(log_file={"desc": "test_vas_lehd_tsp_ood", "filename": "log.txt"})
    logger = logging.getLogger("root")

    results = {}
    for dist in args.distributions:
        for scale in args.scales:
            data_path = os.path.join(args.data_dir, f"{dist}{scale}.txt")
            if not os.path.exists(data_path):
                logger.warning("Skipping missing dataset: %s", data_path)
                continue

            env_params = {
                "mode": "test",
                "data_path": data_path,
                "sub_path": False,
                "RRC_budget": args.rrc_budget,
                "RRC_range": args.rrc_range,
            }
            model_params = {
                "mode": "test",
                "embedding_dim": 128,
                "sqrt_embedding_dim": 128 ** 0.5,
                "decoder_layer_num": 6,
                "qkv_dim": 16,
                "head_num": 8,
                "ff_hidden_dim": 512,
                "image_resolution": args.image_resolution,
                "vision_backbone": args.vision_backbone,
            }
            tester_params = {
                "use_cuda": not args.no_cuda,
                "cuda_device_num": args.cuda_device_num,
                "test_episodes": args.test_episodes,
                "test_batch_size": args.test_batch_size,
                "model_load": {"checkpoint_path": _resolve_path(args.checkpoint)},
            }

            tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
            score_opt, score_stu, gap = tester.run()
            results[f"{dist}{scale}"] = (score_opt, score_stu, gap)

    logger.info("================ OOD Summary ================")
    for name, (opt, stu, gap) in results.items():
        logger.info("%-16s | Opt: %.4f | VAS-LEHD: %.4f | Gap: %.4f%%", name, opt, stu, gap)


if __name__ == "__main__":
    main()
