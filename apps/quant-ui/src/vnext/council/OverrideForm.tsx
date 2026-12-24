import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiPost } from "../../api/client";
import type { CouncilFinding, CouncilOverride, CouncilReview } from "../../api/types";
import { t } from "../../i18n";

const MIN_REASON = 8;

type Verdict = CouncilOverride["verdict"];

/** A person overrules one role. The original verdict stays on record next to it. */
export function OverrideForm({ review, finding }: { review: CouncilReview; finding: CouncilFinding }): JSX.Element {
  const queryClient = useQueryClient();
  const missingEvidence = finding.verdict === "unknown";
  const [verdict, setVerdict] = useState<Verdict>(missingEvidence ? "blocked" : "warn");
  const [author, setAuthor] = useState("");
  const [reason, setReason] = useState("");
  const submit = useMutation({
    mutationFn: () => {
      if (missingEvidence && verdict !== "blocked") throw new Error(t("证据不足只能改判为否决。要通过，先补证据再审查。"));
      return apiPost<CouncilOverride>("/council/overrides", {
        subjectType: review.subject.type,
        subjectId: review.subject.id,
        subjectContentHash: review.subject.contentHash,
        candidateId: review.subject.candidateId,
        roleId: finding.roleId,
        findingHash: finding.findingHash,
        originalVerdict: finding.verdict,
        verdict,
        reason,
        author,
        protocolVersion: review.protocolVersion,
        policyFingerprint: review.policyFingerprint,
      });
    },
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ["council-review", review.subject.id] }),
  });
  return (
    <details>
      <summary>{t("人工改判")}</summary>
      <form className="council-override" onSubmit={(event) => { event.preventDefault(); submit.mutate(); }}>
        <p>{t("原裁决和改判都会留在记录里，不能删除。{0}", missingEvidence ? t("证据不足只能改判为否决。") : "")}</p>
        <label className="atlas-field"><span>{t("改判为")}</span>
          <select value={verdict} onChange={(event) => setVerdict(event.target.value as Verdict)}>
            <option value="pass" disabled={missingEvidence}>{t("通过")}</option>
            <option value="warn" disabled={missingEvidence}>{t("保留意见")}</option>
            <option value="blocked">{t("否决")}</option>
          </select>
        </label>
        <label className="atlas-field"><span>{t("决策人")}</span><input value={author} onChange={(event) => setAuthor(event.target.value)} required /></label>
        <label className="atlas-field"><span>{t("理由（至少 {0} 个字）", MIN_REASON)}</span><textarea rows={3} value={reason} onChange={(event) => setReason(event.target.value)} required minLength={MIN_REASON} /></label>
        <button type="submit" className="atlas-action" data-variant="primary" disabled={submit.isPending || !author.trim() || reason.trim().length < MIN_REASON}>{submit.isPending ? t("正在记录") : t("记录改判")}</button>
        {submit.error ? <p role="alert">{submit.error.message}</p> : null}
      </form>
    </details>
  );
}
