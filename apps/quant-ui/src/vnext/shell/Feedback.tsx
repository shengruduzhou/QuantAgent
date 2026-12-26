import { ChatText } from "@phosphor-icons/react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { apiDelete, apiPost } from "../../api/client";
import { useApi } from "../../hooks/useApi";
import { language, t } from "../../i18n";
import { beijingTime } from "../../utils/format";
import { moduleForVNextPath } from "../workspace/modules";
import { useDialog } from "./useDialog";

export interface FeedbackNote {
  id: string; createdAt: string | null; page: string | null; kind: "problem" | "wish"; text: string | null;
  state: "open" | "planned" | "done" | "declined"; answer: string | null; answeredAt: string | null;
}

const STATE: Record<FeedbackNote["state"], { label: string; tone?: string }> = {
  open: { label: t("待处理") }, planned: { label: t("已计划"), tone: "primary" }, done: { label: t("已完成"), tone: "success" }, declined: { label: t("暂不做"), tone: "warning" },
};
const KINDS: Array<[FeedbackNote["kind"], string]> = [["problem", t("有问题")], ["wish", t("想要")]];

/** A note on the open page. The agents who improve the workstation read the notes and answer here. */
export function Feedback({ page }: { page: string }): JSX.Element {
  const [open, setOpen] = useState(false);
  const [kind, setKind] = useState<FeedbackNote["kind"]>("problem");
  const [text, setText] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const dialog = useDialog<HTMLDivElement>(open, () => setOpen(false));
  const field = useRef<HTMLTextAreaElement>(null);
  const client = useQueryClient();
  const notes = useApi<FeedbackNote[]>(["feedback"], open ? "/feedback" : null);
  const send = useMutation({
    mutationFn: () => apiPost<FeedbackNote>("/feedback", { page, kind, text: text.trim(), language, width: window.innerWidth }),
    onSuccess: () => { setText(""); withdraw.reset(); void client.invalidateQueries({ queryKey: ["feedback"] }); },
  });
  const withdraw = useMutation({
    mutationFn: (id: string) => apiDelete(`/feedback/${id}`),
    onSuccess: () => { send.reset(); field.current?.focus(); }, // the button that was pressed goes away with its remark
    onSettled: () => void client.invalidateQueries({ queryKey: ["feedback"] }),
  });
  useEffect(() => {
    if (!open) return undefined;
    field.current?.focus();
    const press = (event: PointerEvent): void => { if (!box.current?.contains(event.target as Node)) setOpen(false); };
    window.addEventListener("pointerdown", press);
    return () => window.removeEventListener("pointerdown", press);
  }, [open]);
  const submit = (event: FormEvent): void => { event.preventDefault(); if (text.trim() && !send.isPending) send.mutate(); };
  return (
    <div className="vnext-feedback" ref={box}>
      <button type="button" className="vnext-icon-button" aria-expanded={open} aria-label={t("写反馈")} title={t("写反馈")} onClick={() => setOpen(!open)}><ChatText size={18} /></button>
      {open ? (
        <div ref={dialog} className="vnext-feedback-panel" role="dialog" aria-label={t("反馈")}>
          <form onSubmit={submit}>
            <strong>{t("对“{0}”的反馈", moduleForVNextPath(page).label)}</strong>
            <div role="radiogroup" aria-label={t("类型")}>
              {KINDS.map(([id, label]) => <label key={id}><input type="radio" name="feedback-kind" checked={kind === id} onChange={() => setKind(id)} />{label}</label>)}
            </div>
            <textarea ref={field} aria-label={t("内容")} rows={4} maxLength={2000} value={text} placeholder={t("哪里不对，或者想看到什么")} onChange={(event) => setText(event.target.value)} />
            <button type="submit" className="atlas-action" data-variant="primary" disabled={!text.trim() || send.isPending}>{send.isPending ? t("正在保存") : t("保存")}</button>
            {send.error ? <p role="alert">{send.error.message}</p> : null}
            {text || !(send.isSuccess || withdraw.isSuccess) ? null : <p role="status">{withdraw.isSuccess ? t("已收回。") : t("已保存。处理后在下面答复。")}</p>}
          </form>
          {withdraw.error ? <p role="alert">{t("没有收回：{0}。", withdraw.error.message)}</p> : null}
          {notes.data?.data?.length ? (
            <ul aria-label={t("以前的反馈")}>
              {notes.data.data.slice(0, 8).map((note) => (
                <li key={note.id}>
                  <span className="ops-state" data-tone={STATE[note.state].tone}>{STATE[note.state].label}</span> <small>{["", note.page && t("写在“{0}”", moduleForVNextPath(note.page).label), beijingTime(note.createdAt)].filter((part) => part !== null).join(" · ")}</small>
                  <p>{note.text ?? t("这条反馈读不出来。")}</p>
                  {note.answer ? <p><strong>{t("答复")}</strong> {note.answer}</p> : null}
                  {note.state === "open" && note.text ? <button type="button" className="atlas-action" aria-label={t("收回：{0}", note.text)} disabled={withdraw.isPending} onClick={() => withdraw.mutate(note.id)}>{t("收回")}</button> : null}
                </li>
              ))}
            </ul>
          ) : notes.error ? <p role="alert">{t("读不到{0}：{1}", t("以前的反馈"), notes.error.message)}</p> : null}
        </div>
      ) : null}
    </div>
  );
}
