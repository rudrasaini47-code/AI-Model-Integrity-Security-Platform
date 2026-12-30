"""Signed records linking an input file, a model file and the model's output."""
import base64, hashlib, json, os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization as s
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

PREPROCESSING = "RGB, 224x224 bilinear, ImageNet mean/std"

def load_or_create_key(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        pem = Ed25519PrivateKey.generate().private_bytes(
            s.Encoding.PEM, s.PrivateFormat.PKCS8, s.NoEncryption())
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(pem)
    return s.load_pem_private_key(path.read_bytes(), password=None)

def public_pem(key):
    return key.public_key().public_bytes(s.Encoding.PEM, s.PublicFormat.SubjectPublicKeyInfo)

def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def run_model(image_path, model_path):
    import torch
    from PIL import Image
    im = Image.open(image_path).convert("RGB").resize((224, 224), Image.BILINEAR)
    x = (np.asarray(im, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = torch.from_numpy(x.transpose(2, 0, 1)[None].astype(np.float32))
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    with torch.inference_mode():
        return model(x).flatten().tolist()

def create_record(image_path, model_path, key, infer=run_model):
    output = infer(image_path, model_path)
    body = {"input_sha256": _hash(image_path), "model_sha256": _hash(model_path),
            "preprocessing": PREPROCESSING, "output": output,
            "top1_index": int(np.argmax(output)),
            "created_utc": datetime.now(timezone.utc).isoformat()}
    return {"body": body, "signature": base64.b64encode(key.sign(_canonical(body))).decode()}

def verify_record(record, image_path, model_path, public_key_pem, infer=run_model):
    checks = {"signature": False, "input": False, "model": False, "output_reproduced": False}
    body = record["body"]
    try:
        s.load_pem_public_key(public_key_pem).verify(
            base64.b64decode(record["signature"]), _canonical(body))
        checks["signature"] = True
    except (InvalidSignature, ValueError):
        pass
    checks["input"] = _hash(image_path) == body.get("input_sha256")
    checks["model"] = _hash(model_path) == body.get("model_sha256")
    # Only run a model that matches a validly signed record.
    if checks["signature"] and checks["input"] and checks["model"]:
        new = np.asarray(infer(image_path, model_path))
        old = np.asarray(body["output"])
        checks["output_reproduced"] = new.shape == old.shape and bool(np.allclose(new, old, rtol=1e-4, atol=1e-4))
    return {"module": "inference_provenance",
            "status": "VERIFIED" if all(checks.values()) else "FAILED", "checks": checks}
