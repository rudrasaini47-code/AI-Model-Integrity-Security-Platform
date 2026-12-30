"""Streamlit page for the assurance modules. Run: streamlit run app.py"""
import json, tempfile, zipfile
from pathlib import Path
import streamlit as st
from assurance.dataset_integrity import assess_dataset
from assurance.shift_detection import assess_shift
from assurance.provenance import load_or_create_key, public_pem, create_record, verify_record
from assurance.dashboard import build_findings, MODULES

st.set_page_config(page_title="AI model assurance", layout="wide")
st.title("AI model assurance")
st.write("Check training images, compare models and spot changes in new data. "
         "Results are signals to review, not proof of tampering.")

def save(upload, folder, name=None):
    path = Path(folder) / (name or Path(upload.name).name)
    path.write_bytes(upload.getvalue())
    return str(path)

def unzip(upload, folder, name):
    target = Path(folder) / name
    with zipfile.ZipFile(upload) as z:
        z.extractall(target)
    return str(target)

def show(result, key):
    status = result.get("status", "UNKNOWN")
    good = status in ("NO_BASIC_ANOMALY_FOUND", "PASS_WITH_LIMITATIONS", "NO_MATERIAL_SHIFT_DETECTED", "VERIFIED")
    (st.success if good else st.warning)(status.replace("_", " ").capitalize())
    st.download_button("Download report", json.dumps(result, indent=2), f"{key}.json", key=f"download_{key}")
    with st.expander("Full report"):
        st.json(result)

def run(key, action):
    try:
        with st.spinner("Checking..."), tempfile.TemporaryDirectory() as tmp:
            st.session_state[key] = action(tmp)
    except Exception as exc:
        st.session_state.pop(key, None)
        st.error(f"The check could not finish. {type(exc).__name__}: {exc}")

data_tab, model_tab, shift_tab, prov_tab, dash_tab = st.tabs(
    ["Training data", "Model integrity", "Distribution shift", "Inference provenance", "Assurance dashboard"])

with data_tab:
    images = st.file_uploader("Images (.zip)", type="zip", key="d_zip")
    kind = st.radio("Labels", ["None", "YOLO", "COCO"], horizontal=True)
    labels = classes = None
    if kind == "YOLO":
        labels = st.file_uploader("YOLO label files (.zip)", type="zip")
        classes = st.file_uploader("Class names (.txt, optional)", type="txt")
    elif kind == "COCO":
        labels = st.file_uploader("COCO annotations (.json)", type="json")
    threshold = st.slider("Similar-image sensitivity (higher flags more)", 0, 10, 4)
    if st.button("Check dataset", disabled=not images or (kind != "None" and not labels)):
        def check(tmp):
            coco = save(labels, tmp, "coco.json") if kind == "COCO" else None
            yolo = unzip(labels, tmp, "labels") if kind == "YOLO" else None
            names = save(classes, tmp, "classes.txt") if classes else None
            return assess_dataset(unzip(images, tmp, "images"), f"{tmp}/r.json",
                                  coco, yolo, names, threshold)
        run("dataset", check)
    if r := st.session_state.get("dataset"):
        a, b, c, d = st.columns(4)
        a.metric("Images", r["total_image_files"])
        b.metric("Unreadable", len(r["corrupt_or_unreadable_images"]))
        c.metric("Exact duplicate groups", len(r["exact_duplicate_groups"]))
        d.metric("Similar-image groups", len(r["perceptual_duplicate_groups"]))
        if r["class_folder_counts"]:
            st.bar_chart(r["class_folder_counts"])
        show(r, "dataset")

with model_tab:
    st.write("Both models must be TorchScript. Only load model files you trust.")
    ref = st.file_uploader("Trusted model (.pt)", type="pt")
    cand = st.file_uploader("Model to check (.pt)", type="pt")
    probes = st.file_uploader("Probe inputs (.npy)", type="npy")
    if st.button("Compare models", disabled=not (ref and cand and probes)):
        def check(tmp):
            from assurance.model_integrity import assess_models
            return assess_models(save(ref, tmp, "ref.pt"), save(cand, tmp, "cand.pt"),
                                 save(probes, tmp, "probes.npy"), f"{tmp}/r.json")
        run("model", check)
    if r := st.session_state.get("model"):
        if "top1_agreement" in r:
            a, b = st.columns(2)
            a.metric("Top-1 agreement", f"{r['top1_agreement']:.1%}")
            b.metric("Mean output difference", f"{r['mean_absolute_output_difference']:.6f}")
        show(r, "model")

with shift_tab:
    left, right = st.columns(2)
    old = left.file_uploader("Reference images (.zip)", type="zip")
    new = right.file_uploader("Incoming images (.zip)", type="zip")
    if st.button("Check for shift", disabled=not (old and new)):
        run("shift", lambda tmp: assess_shift(unzip(old, tmp, "ref"), unzip(new, tmp, "new"), f"{tmp}/r.json"))
    if r := st.session_state.get("shift"):
        st.metric("Features that changed", f"{round(r['risk_score'] * 6)} of 6")
        st.dataframe(r["feature_comparisons"])
        show(r, "shift")

with prov_tab:
    st.write("Create a signed record of one prediction, then verify it later. Only load model files you trust.")
    key = load_or_create_key(Path(__file__).parent / "keys" / "signing_key.pem")
    st.download_button("Download public key", public_pem(key), "public_key.pem")
    image = st.file_uploader("Input image", type=["png", "jpg", "jpeg"], key="p_img")
    model = st.file_uploader("Model (.pt)", type="pt", key="p_model")
    record = st.file_uploader("Record to verify (.json)", type="json", key="p_rec")
    other = st.file_uploader("Public key (only for records signed elsewhere)", type="pem")
    if st.button("Create signed record", disabled=not (image and model)):
        def make(tmp):
            return create_record(save(image, tmp, "input"), save(model, tmp, "model.pt"), key)
        run("record", make)
    if rec := st.session_state.get("record"):
        st.download_button("Download signed record", json.dumps(rec, indent=2), "record.json")
    if st.button("Verify record", disabled=not (image and model and record)):
        def check(tmp):
            pem = other.getvalue() if other else public_pem(key)
            return verify_record(json.loads(record.getvalue()), save(image, tmp, "input"),
                                 save(model, tmp, "model.pt"), pem)
        run("provenance", check)
    if r := st.session_state.get("provenance"):
        st.table({"check": list(r["checks"]), "passed": ["Yes" if v else "No" for v in r["checks"].values()]})
        show(r, "provenance")

with dash_tab:
    reports = {k: st.session_state[k] for k in MODULES if k in st.session_state}
    missing = [v for k, v in MODULES.items() if k not in reports]
    if missing:
        st.info("Not checked in this session: " + ", ".join(missing))
    findings = build_findings(reports)
    for col, level in zip(st.columns(3), ["High", "Medium", "Low"]):
        col.metric(level, sum(f["severity"] == level for f in findings))
    if findings:
        st.dataframe(findings)
        for f in findings:
            with st.expander(f"{f['severity']}: {f['finding']} ({f['module']})"):
                st.write(f"**Confidence:** {f['confidence']}")
                st.write(f"**Evidence:** {f['evidence']}")
                st.write(f"**Action:** {f['recommended_action']}")
        st.download_button("Download findings", json.dumps(findings, indent=2), "findings.json")
    elif reports:
        st.success("No findings from the checks that were run. This does not prove the system is safe.")
