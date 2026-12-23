"""Sina latest-vintage statements as one wide row per (symbol, report_period).

Every column here is the value in force at ``vendor_publish_date``, the LAST
publication that carried the period. None of it may be joined on the original
announcement date; ``pit_fundamentals`` decides from when a row is usable.
"""

from __future__ import annotations

from typing import Mapping

import pandas as pd

SINA_FIELDS: dict[str, dict[str, str]] = {
    "income": {
        "BIZTOTINCO": "total_revenue", "BIZINCO": "revenue", "BIZTOTCOST": "total_cost",
        "BIZCOST": "operating_cost", "BIZTAX": "taxes_and_surcharges",
        "SALESEXPE": "selling_expense", "MANAEXPE": "admin_expense", "DEVEEXPE": "rd_expense",
        "FINEXPE": "finance_expense", "PERPROFIT": "operating_profit", "TOTPROFIT": "total_profit",
        "INCOTAXEXPE": "income_tax", "NETPROFIT": "net_profit", "PARENETP": "net_profit_parent",
        "BASICEPS": "basic_eps",
        # banks, insurers and brokers come in their own templates
        "NETPARECOMPPROF": "net_profit_parent", "NETPARESHARPROF": "net_profit_parent"},
    "balance": {
        "CURFDS": "cash", "ACCORECE": "accounts_receivable", "INVE": "inventory",
        "TOTCURRASSET": "current_assets", "FIXEDASSENET": "fixed_assets", "GOODWILL": "goodwill",
        "INTAASSET": "intangible_assets", "TOTASSET": "total_assets", "SHORTTERMBORR": "short_term_debt",
        "TOTALCURRLIAB": "current_liabilities", "LONGBORR": "long_term_debt", "BDSPAYA": "bonds_payable",
        "TOTLIAB": "total_liabilities", "PAIDINCAPI": "paid_in_capital",
        "PARESHARRIGH": "equity_parent", "MINYSHARRIGH": "minority_equity", "RIGHAGGR": "total_equity",
        "CAPISTOCK": "paid_in_capital", "PARECOMPTOTEQUI": "equity_parent", "PARECOMPSHARRIGHT": "equity_parent"},
    "cashflow": {
        "LABORGETCASH": "cash_from_sales", "MANANETR": "operating_cash_flow",
        "ACQUASSETCASH": "capex", "INVNETCASHFLOW": "investing_cash_flow",
        "FINNETCFLOW": "financing_cash_flow"},
}


def parse_payload(cached: Mapping) -> pd.DataFrame:
    """Rows of one cached response (see ``scripts/u0_fundamentals.py``)."""
    wanted = SINA_FIELDS[cached["statement"]]
    rows = []
    for period, report in (cached.get("report_list") or {}).items():
        row: dict[str, object] = {
            "symbol": cached["symbol"], "report_period": period,
            "vendor_publish_date": report.get("publish_date"),
            "vendor_entry_time": report.get("update_time"),
            "vendor_document": report.get("data_source"), "consolidation": report.get("rType"),
            "currency": report.get("rCurrency"), "audit_opinion": report.get("audit_opinion") or None}
        for code, _title, value in report["data"]:
            name = wanted.get(code)
            if name and name not in row:
                row[name] = float(value)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=["symbol", "report_period", "vendor_publish_date",
                                        "vendor_entry_time", "vendor_document", "consolidation",
                                        "currency", "audit_opinion", *dict.fromkeys(wanted.values())])
    for column in ("report_period", "vendor_publish_date"):
        frame[column] = pd.to_datetime(frame[column], format="%Y%m%d", errors="coerce")
    frame["vendor_entry_time"] = pd.to_datetime(frame["vendor_entry_time"], unit="s", errors="coerce")
    frame["source"] = "sina"
    frame["source_endpoint"] = cached["endpoint"]
    frame["retrieved_at"] = cached["retrieved_at"]
    return frame
