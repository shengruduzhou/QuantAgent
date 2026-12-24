import { useRegister, type QuestionStatus } from "../../api/register";
import type { Tone } from "../operations/labels";
import { ScrollTable } from "../workbench/parts";

const STATUS: Record<QuestionStatus, { label: string; tone: Tone }> = {
  preparing: { label: "准备中", tone: "neutral" },
  registered: { label: "已登记，未运行", tone: "neutral" },
  running: { label: "进行中", tone: "neutral" },
  passed: { label: "通过", tone: "success" },
  failed: { label: "未通过", tone: "danger" },
  inconclusive: { label: "无法判定", tone: "warning" },
  blocked: { label: "没有跑成", tone: "warning" },
};

/** Every question registered before it was tested, with its answer: failures stay listed. */
export function ResearchQuestions(): JSX.Element {
  const register = useRegister();
  const questions = register.data?.data.questions;
  return (
    <section className="atlas-surface" aria-labelledby="questions-title">
      <header className="atlas-surface-header"><h2 id="questions-title">研究问题</h2><small>先登记标准，再看结果</small></header>
      {questions?.length ? (
        <ScrollTable label="研究问题">
          <thead><tr><th scope="col">问题</th><th scope="col">状态</th><th scope="col">结果</th></tr></thead>
          <tbody>
            {questions.map((item) => (
              <tr key={item.id}>
                <td><strong>{item.question}</strong><small>{item.kind === "edge" ? "收益" : "工程"}，{item.id}</small></td>
                <td><span className="atlas-chip" data-tone={STATUS[item.status].tone}>{STATUS[item.status].label}</span></td>
                <td>{item.result ?? "还没有结果"}{item.registration ? <small><code>{item.registration}</code></small> : null}</td>
              </tr>
            ))}
          </tbody>
        </ScrollTable>
      ) : <p className="atlas-surface-body">{register.isPending ? "正在读取。" : "读不到研究登记。"}</p>}
    </section>
  );
}
