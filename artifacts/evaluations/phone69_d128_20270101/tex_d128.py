"""Render the two paper tables from the D128 snapshot. Needs LaTeX booktabs."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def records(name):
    with (ROOT / name).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def numeric(record, field, bold=False):
    value = f"{float(record[field]):.4f}"
    if bold:
        return r"\textbf{" + value + "}"
    return value


def emit(name, lines):
    (ROOT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    main = records("main.csv")
    assert len(main) == 12
    lines = [
        r"% Requires \usepackage{booktabs}.",
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{@{}r rr rr rr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Stride 4} & \multicolumn{2}{c}{TadaStride} & \multicolumn{2}{c}{Gate7} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
        r"Layers & PER (\%) & GMAC & PER (\%) & GMAC & PER (\%) & GMAC \\",
        r"\midrule",
    ]
    for depth in (6, 8, 10, 12):
        items = [r for r in main if int(r["layers"]) == depth]
        assert [r["method"] for r in items] == ["Stride4", "TadaStride", "Gate7"]
        cells = [str(depth)]
        for item in items:
            for key in ("PER69_percent", "GMAC_30s"):
                best = float(item[key]) == min(float(row[key]) for row in items)
                text = numeric(item, key, best)
                if key == "PER69_percent" and item["ID"].endswith("_ddp"):
                    text += r"$^{*}$"
                cells.append(text)
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{Phone error rates (PER) on LibriSpeech test-clean with beam 20 after training on 460 hours. "
        r"All encoders use 128 channels, eight heads, and feed-forward width 512. "
        r"GMAC counts encoder and compression operations for 30 seconds of audio. "
        r"Adaptive lengths are calibrated on the full test split. Bold marks the lowest value at each depth. "
        r"TadaStride uses the initial runs. $^{*}$The 12-layer Gate7 result comes from a four-GPU rerun with a staged training batch budget.}",
        r"\label{tab:phone69-d128}", r"\end{table*}",
    ]
    emit("table.tex", lines)
    variants = records("ablation.csv")
    assert [r["code"] for r in variants] == ["Full", "A", "B", "C", "D", "E"]
    labels = {"Full":"Gate7", "A":"Extrema centers", "B":"Seven-frame weighting",
              "C":"No frame reduction", "D":"Gate7", "E":"No compression"}
    lines = [
        r"% Requires \usepackage{booktabs}. Pending evaluations are excluded.",
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}llcrrrr@{}}",r"\toprule",
        r"Model & After layer 1 & Pooled K/V & Frames & Errors & PER (\%) & GMAC \\",
        r"\midrule",r"\multicolumn{7}{@{}l}{\textit{12-layer encoders, width 128}} \\",
    ]
    for item in variants:
        tag = item["code"]
        if item["status"] != "verified":
            continue
        if tag == "E":
            assert item["layers"] == "10" and item["scope"] == "legacy only"
            lines += [r"\midrule",
                      r"\multicolumn{7}{@{}l}{\textit{Historical reference only, 10 layers, width 128}} \\"]
        else:
            assert item["layers"] == "12"
        cells = [tag, labels[tag], "Yes" if item["KV_segmentation"] == "extrema" else "No",
                 f"{int(item['output_frames_30s']):,}", f"{int(item['phone_errors']):,}",
                 numeric(item, "PER69_percent"), numeric(item, "GMAC_30s")]
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\bottomrule",r"\end{tabular}",
        r"\caption{D128 variants on the same 2,620 test-clean utterances. Frames and encoder GMAC are projected to 30 seconds. "
        r"Pooled K/V replaces keys and values with projections of segment means while retaining each query. "
        r"A and B retain all extrema. The full model also selects centers and uses a different training batch schedule. "
        r"E uses an earlier 10-layer checkpoint with stride one and full self-attention. It is excluded from the 12-layer comparison.}",
        r"\label{tab:phone69-g12-ablation}",r"\end{table*}",
    ]
    emit("ablation.tex", lines)


if __name__ == "__main__":
    main()
