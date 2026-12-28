import argparse
import json
from .dataset_integrity import assess_dataset
from .shift_detection import assess_shift

def main():
    parser = argparse.ArgumentParser(prog="assurance",
        description="Offline AI training-data and model assurance prototype")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("dataset-check", help="Screen images and optional COCO/YOLO labels.")
    p.add_argument("--images", required=True, help="Root directory containing images")
    p.add_argument("--out", default="dataset_report.json")
    p.add_argument("--coco-json")
    p.add_argument("--yolo-labels")
    p.add_argument("--yolo-classes")
    p.add_argument("--phash-threshold", type=int, default=4)

    p = sub.add_parser("model-check", help="Compare TorchScript models on fixed NCHW probes.")
    p.add_argument("--reference", required=True)
    p.add_argument("--candidate", required=True)
    p.add_argument("--probes", required=True, help="NumPy .npy tensor, shape [N,C,H,W]")
    p.add_argument("--out", default="model_report.json")
    p.add_argument("--device", default="cpu")
    p.add_argument("--mean-abs-threshold", type=float, default=1e-3)
    p.add_argument("--agreement-threshold", type=float, default=0.99)

    p = sub.add_parser("shift-check", help="Compare reference and incoming image folders.")
    p.add_argument("--reference-dir", required=True)
    p.add_argument("--incoming-dir", required=True)
    p.add_argument("--out", default="shift_report.json")
    p.add_argument("--alpha", type=float, default=0.01)

    args = parser.parse_args()
    if args.command == "dataset-check":
        result = assess_dataset(args.images, args.out, args.coco_json, args.yolo_labels,
                                args.yolo_classes, args.phash_threshold)
    elif args.command == "model-check":
        from .model_integrity import assess_models
        result = assess_models(args.reference, args.candidate, args.probes, args.out,
                               args.device, args.mean_abs_threshold, args.agreement_threshold)
    else:
        result = assess_shift(args.reference_dir, args.incoming_dir, args.out, args.alpha)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
