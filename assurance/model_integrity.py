"""Reference-based TorchScript model comparison on fixed NCHW probes."""
from pathlib import Path
import numpy as np
from .utils import write_json

def _extract_tensor(output, torch):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    if isinstance(output, dict):
        for key in sorted(output):
            if isinstance(output[key], torch.Tensor):
                return output[key]
    raise TypeError("Model output must contain a torch.Tensor.")

def assess_models(reference_path, candidate_path, probes_path, output_path,
                  device="cpu", mean_abs_threshold=1e-3, agreement_threshold=0.99):
    # Lazy import: dataset and shift commands, and CLI help, do not require torch.
    import torch
    from .dataset_integrity import _sha256

    arr = np.load(probes_path)
    if arr.ndim != 4:
        raise ValueError("Probe file must be NCHW: [N,C,H,W].")
    x = torch.from_numpy(arr.astype(np.float32)).to(device)
    ref = torch.jit.load(reference_path, map_location=device).eval()
    cand = torch.jit.load(candidate_path, map_location=device).eval()

    with torch.inference_mode():
        ref_out = _extract_tensor(ref(x), torch).detach().float().cpu()
        cand_out = _extract_tensor(cand(x), torch).detach().float().cpu()

    ref_hash, cand_hash = _sha256(reference_path), _sha256(candidate_path)
    if ref_out.shape != cand_out.shape:
        result = {
            "module": "model_integrity", "status": "REVIEW",
            "reason": "Reference and candidate output shapes differ.",
            "reference_output_shape": list(ref_out.shape),
            "candidate_output_shape": list(cand_out.shape)
        }
    else:
        delta = (ref_out - cand_out).abs()
        mean_abs = float(delta.mean().item())
        max_abs = float(delta.max().item()) if delta.numel() else 0.0
        if ref_out.ndim >= 2 and ref_out.shape[-1] > 1:
            agreement = float((ref_out.argmax(-1) == cand_out.argmax(-1)).float().mean().item())
        else:
            agreement = 1.0 if mean_abs <= mean_abs_threshold else 0.0
        suspicious = ref_hash != cand_hash and (
            mean_abs > mean_abs_threshold or agreement < agreement_threshold
        )
        result = {
            "module": "model_integrity",
            "status": "REVIEW" if suspicious else "PASS_WITH_LIMITATIONS",
            "reference_sha256": ref_hash,
            "candidate_sha256": cand_hash,
            "same_file_digest": ref_hash == cand_hash,
            "probe_count": int(x.shape[0]),
            "mean_absolute_output_difference": mean_abs,
            "maximum_absolute_output_difference": max_abs,
            "top1_agreement": agreement,
            "thresholds": {"mean_absolute_difference": mean_abs_threshold,
                           "top1_agreement": agreement_threshold},
            "reason": "Candidate differs from reference on supplied probes." if suspicious
                      else "No material difference detected on supplied probes."
        }
    result["limitations"] = [
        "Supports TorchScript only in this prototype; not arbitrary .pth checkpoints or ONNX yet.",
        "Reference comparison is not proof that a model is benign.",
        "A backdoor may not activate on the supplied probe set.",
        "Different weights can produce similar behaviour; thresholds require calibration.",
        "The probe tensor must use the same preprocessing expected by both models."
    ]
    write_json(output_path, result)
    return result
