# -*- coding: utf-8 -*-
"""Patch method-design paragraphs with implementation-practice explanations."""

from pathlib import Path
import zipfile

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt


def set_paragraph_text(paragraph, text: str) -> None:
    paragraph.clear()
    run = paragraph.add_run(text)
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    run._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    run.font.size = Pt(11)


def main() -> None:
    src = list(Path("D:/").glob("experiment_report_*.docx"))[0]
    out = Path("reports/experiment_report_method_impl_revised.docx")
    doc = Document(src)

    replacements = {
        44: (
            "在代码实现上，Direct 方法对应 run_experiment.py 中的 "
            "build_messages(question, method='direct') 与 run_direct_or_cot 函数。"
            "程序为 Direct 单独设置较短的 DIRECT_USER_PROMPT，明确要求模型不输出推理过程，"
            "只返回最终数值答案；生成阶段使用 max_new_tokens=64、do_sample=False，"
            "保证输出尽量短且结果可复现。模型生成完成后，脚本调用统一的 extract_answer "
            "函数抽取数值，再通过 normalize_answer 与 gold_answer 进行字符串级匹配。"
            "由于 Direct 与其他方法共用同一套答案抽取和评价逻辑，因此实验差异主要来自"
            "提示模板和生成长度设置，而不是评估过程差异。"
        ),
        47: (
            "在代码实现上，CoT 方法仍由 run_direct_or_cot 函数执行，但 prompt 模板切换为 "
            "COT_USER_PROMPT。该模板要求模型 step by step 推理，并在末尾按照 "
            "Final Answer: number 的格式给出最终答案。生成参数设置为 max_new_tokens=512、"
            "do_sample=False，使模型有足够空间展开中间推理，同时保持贪心解码的可复现性。"
            "CoT 输出通常包含大量中间数字，因此答案抽取函数会优先匹配 Final Answer 后的数字；"
            "如果模型没有严格遵守格式，再退化为抽取全文最后一个数字。这样的实现既保留了"
            "推理过程，又保证最终评估仍能落到统一的数值答案上。"
        ),
        50: (
            "在代码实现上，Self-Consistency 由 run_self_consistency 函数单独处理。"
            "程序首先复用 CoT prompt，然后对同一道题循环生成 sample_num 次输出；"
            "本实验默认 sample_num=5，生成时开启 do_sample=True，并设置 temperature=0.7、"
            "top_p=0.9，以获得具有一定差异性的推理路径。每次采样的完整输出都会保存到 "
            "outputs 列表中，对应抽取出的答案保存到 sample_answers 列表中。随后 majority_vote "
            "函数会过滤无法抽取的空答案，并使用 Counter 统计出现频率最高的候选答案作为 "
            "pred_answer。最终 JSONL 结果同时保存所有采样输出、每次抽取答案和投票后的最终答案，"
            "便于后续检查投票是否合理。"
        ),
    }

    for idx, text in replacements.items():
        set_paragraph_text(doc.paragraphs[idx], text)

    out.parent.mkdir(exist_ok=True)
    doc.save(out)

    with zipfile.ZipFile(out) as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
    for marker in [
        "build_messages",
        "COT_USER_PROMPT",
        "run_self_consistency",
        "majority_vote",
        "在代码实现上",
    ]:
        if marker not in xml:
            raise RuntimeError(f"修订后文档缺少关键内容：{marker}")
    if "????" in xml:
        raise RuntimeError("修订后文档仍存在连续问号，疑似编码异常。")
    print(out)


if __name__ == "__main__":
    main()
