"""Turn module reports into findings. Severity and confidence are fixed rules, not probabilities."""
ORDER = {"High": 0, "Medium": 1, "Low": 2}
MODULES = {"dataset": "Training data", "model": "Model integrity",
           "shift": "Distribution shift", "provenance": "Inference provenance"}

def build_findings(reports):
    out = []
    def add(module, severity, confidence, finding, evidence, action):
        out.append({"module": MODULES[module], "severity": severity, "confidence": confidence,
                    "finding": finding, "evidence": evidence, "recommended_action": action})
    if d := reports.get("dataset"):
        if bad := d.get("corrupt_or_unreadable_images"):
            add("dataset", "Medium", "High", "Unreadable images",
                f"{len(bad)} file(s), e.g. {bad[0]['path']}", "Replace or remove these files.")
        if g := d.get("exact_duplicate_groups"):
            add("dataset", "Low", "High", "Exact duplicate images",
                f"{len(g)} group(s), e.g. {g[0]}", "Remove copies and check train/test leakage.")
        if g := d.get("perceptual_duplicate_groups"):
            add("dataset", "Low", "Low", "Similar-looking images",
                f"{len(g)} group(s), may include exact copies", "Review the groups by eye.")
        labels = {**(d.get("yolo_annotation_check") or {}), **(d.get("coco_annotation_check") or {})}
        for name in ("invalid_labels", "annotations_with_missing_image",
                     "annotations_with_unknown_category", "invalid_or_nonpositive_bbox"):
            if items := labels.get(name):
                add("dataset", "Medium", "High", name.replace("_", " ").capitalize(),
                    f"{len(items)} listed, e.g. {items[0]}", "Correct the labels before training.")
    if (m := reports.get("model")) and m.get("status") == "REVIEW":
        agree = m.get("top1_agreement")
        add("model", "High", "High", "Model differs from trusted reference",
            m.get("reason", "") + (f" Top-1 agreement {agree:.1%}." if agree is not None else ""),
            "Do not deploy until the change is explained.")
    if (t := reports.get("shift")) and t.get("status") == "SHIFT_DETECTED":
        changed = [c["feature"] for c in t["feature_comparisons"] if c["significant_at_alpha"]]
        add("shift", "Medium", "Medium", "Incoming images differ from reference",
            f"Changed: {', '.join(changed)}", "Check cameras and data sources; measure accuracy on new data.")
    if t and t.get("unreadable_images"):
        add("shift", "Medium", "High", "Unreadable images",
            f"{len(t['unreadable_images'])} file(s) skipped", "Replace or remove these files.")
    if (p := reports.get("provenance")) and p["status"] == "FAILED":
        failed = [k for k, ok in p["checks"].items() if not ok]
        add("provenance", "High", "High", "Inference record not verified",
            f"Checks not passed: {', '.join(failed)}", "Reject this result and investigate its origin.")
    return sorted(out, key=lambda f: ORDER[f["severity"]])
