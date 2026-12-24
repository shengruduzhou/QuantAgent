import { language, setLanguage, type Language } from "../../i18n";

/** Each language is named in itself, so that a reader of the other one finds it. */
const LANGUAGES: Array<{ id: Language; tag: string; short: string; name: string }> = [
  { id: "zh", tag: "zh-CN", short: "中", name: "中文" },
  { id: "en", tag: "en", short: "EN", name: "English" },
];

export function LanguageSwitcher(): JSX.Element {
  return (
    <div className="vnext-language" role="group" aria-label="语言 / Language">
      {LANGUAGES.map(({ id, tag, short, name }) => (
        <button key={id} type="button" lang={tag} aria-label={name} title={name} aria-pressed={id === language}
          onClick={() => (id === language ? undefined : setLanguage(id))}>{short}</button>
      ))}
    </div>
  );
}
