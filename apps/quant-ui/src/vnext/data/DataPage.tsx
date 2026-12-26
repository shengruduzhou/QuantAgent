import { useSearchParams } from "react-router-dom";
import { SegmentedTabs, WorkbenchHeader } from "../workbench/InstitutionalWorkbench";
import { CleanupView } from "./CleanupView";
import { DatasetsView } from "./DatasetsView";
import { FetchView } from "./FetchView";
import { FilesView } from "./FilesView";
import { SourcesView } from "./SourcesView";
import { t } from "../../i18n";

const VIEWS = [
  { id: "data", label: t("数据集") },
  { id: "sources", label: t("数据来源") },
  { id: "files", label: t("文件") },
  { id: "fetch", label: t("取数") },
  { id: "cleanup", label: t("清理") },
] as const;
type View = (typeof VIEWS)[number]["id"];

export function DataPage(): JSX.Element {
  const [params, setParams] = useSearchParams();
  const query = params.get("query");
  // A link that searches is about files, whatever older name its view carries.
  const view: View = query === null ? VIEWS.find(({ id }) => id === params.get("view"))?.id ?? "data" : "files";
  return (
    <div className="page institutional-workbench">
      <WorkbenchHeader title={t("数据与产物")} description={t("数据各到哪一天，从哪里来，文件在哪里，怎么取数和腾出空间。")} />
      <SegmentedTabs label={t("数据视图")} items={[...VIEWS]} active={view} onChange={(next) => setParams({ view: next })} />
      {view === "data" ? <DatasetsView requested={params.get("dataset")} />
        : view === "sources" ? <SourcesView requested={params.get("source")} />
          : view === "files" ? <FilesView key={query} query={query ?? ""} />
            : view === "fetch" ? <FetchView />
              : <CleanupView />}
    </div>
  );
}
