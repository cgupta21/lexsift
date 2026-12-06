import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from phase07a_quantization_recovery import (
    CAL_PATH,
    EVAL_PATH,
    EXP_DIR,
    SRC_DIR,
    evaluate_calibration_methods,
    load_jsonl,
    run_onnx,
    select_thresholds_1pct,
)
from sklearn.linear_model import LogisticRegression


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(str(SRC_DIR))
    cal_rows = load_jsonl(CAL_PATH)
    eval_rows = load_jsonl(EVAL_PATH)
    y_cal = np.array([r["label"] for r in cal_rows], dtype=int)

    fp32_path = EXP_DIR / "model_fp32.onnx"
    prep_path = EXP_DIR / "model_fp32_prep.onnx"

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    m_cal_fp32, _ = run_onnx(sess_fp32, tokenizer, cal_rows)
    m_eval_fp32, _ = run_onnx(sess_fp32, tokenizer, eval_rows)
    platt_fp32 = LogisticRegression()
    platt_fp32.fit(m_cal_fp32.reshape(-1, 1), y_cal)
    p_eval_fp32 = platt_fp32.predict_proba(m_eval_fp32.reshape(-1, 1))[:, 1]

    model_proto = onnx.load(str(prep_path))
    all_nodes = [n.name for n in model_proto.graph.node if n.name]

    configs = [
        ("int8_selective_layer11_cls", [n for n in all_nodes if "classifier" in n or "layer.11" in n]),
        ("int8_selective_layer10_11_cls", [n for n in all_nodes if "classifier" in n or "layer.11" in n or "layer.10" in n]),
    ]

    out_results = []
    for name, excl in configs:
        out_path = EXP_DIR / f"model_{name}.onnx"
        quantize_dynamic(
            model_input=str(prep_path),
            model_output=str(out_path),
            weight_type=QuantType.QInt8,
            per_channel=True,
            nodes_to_exclude=excl,
        )
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        m_cal, _ = run_onnx(sess, tokenizer, cal_rows)
        m_eval, lat = run_onnx(sess, tokenizer, eval_rows)
        res = evaluate_calibration_methods(
            name,
            m_cal,
            y_cal,
            m_eval,
            eval_rows,
            p_eval_fp32,
            out_path.stat().st_size / (1024 * 1024),
            lat,
        )
        out_results.append(res)
        print(name, "size_mb:", res["size_mb"], "platt:", json.dumps(res["platt"]), "iso:", json.dumps(res["isotonic"]["dev_eval"]), flush=True)

    (EXP_DIR.parent.parent / "results" / "phase07a_selective_compact.json").write_text(
        json.dumps(out_results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
