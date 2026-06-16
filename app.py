import ast
import calendar
import csv
import difflib
import json
import re
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from scipy import stats
from sklearn.ensemble import IsolationForest


DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:3b"
MONTH_LOOKUP = {month.lower(): index for index, month in enumerate(calendar.month_name) if month}
MONTH_LOOKUP.update({month.lower(): index for index, month in enumerate(calendar.month_abbr) if month})
ORDINAL_WEEK_LOOKUP = {
    "first": (1, 7),
    "1st": (1, 7),
    "second": (8, 14),
    "2nd": (8, 14),
    "third": (15, 21),
    "3rd": (15, 21),
    "fourth": (22, 28),
    "4th": (22, 28),
    "last": (22, 31),
    "final": (22, 31),
}


st.set_page_config(
    page_title="AI Data Analyst Agent",
    page_icon="DA",
    layout="wide",
    initial_sidebar_state="expanded",
)


CHART_TYPES = {
    "bar": "Bar chart",
    "line": "Line chart",
    "scatter": "Scatter plot",
    "histogram": "Histogram",
    "box": "Box plot",
    "pie": "Pie chart",
    "heatmap": "Correlation heatmap",
}


SEMANTIC_KEYWORDS = {
    "money": [
        "amount",
        "revenue",
        "sales",
        "price",
        "cost",
        "profit",
        "margin",
        "income",
        "expense",
        "payment",
        "paid",
        "fare",
        "fee",
        "charge",
        "value",
        "total",
        "net",
        "gross",
    ],
    "quantity": ["qty", "quantity", "count", "units", "volume", "stock", "order"],
    "date": ["date", "time", "year", "month", "day", "created", "updated", "timestamp"],
    "id": ["id", "key", "code", "number", "no", "uuid"],
    "person": ["name", "user", "customer", "client", "employee", "person", "patient"],
    "place": ["city", "state", "country", "region", "location", "address", "zone", "market"],
    "product": ["product", "item", "sku", "category", "brand", "model"],
    "score": ["score", "rating", "rank", "grade", "satisfaction", "nps"],
    "status": ["status", "stage", "type", "segment", "class", "group"],
}

BUSINESS_TERMS = {
    "sales": ["sale", "sales", "revenue", "amount", "total", "net", "gross", "value", "price"],
    "profit": ["profit", "margin", "income", "net"],
    "customer": ["customer", "client", "user", "buyer", "account"],
    "product": ["product", "item", "sku", "service", "category", "brand"],
    "region": ["region", "market", "territory", "zone", "state", "country", "city", "location"],
    "date": ["date", "month", "year", "time", "created", "timestamp", "period"],
    "quantity": ["quantity", "qty", "units", "volume", "count"],
    "score": ["score", "rating", "grade", "rank"],
    "agent": ["agent", "salesperson", "representative", "rep", "broker", "advisor"],
}

VALUE_MATCH_STOPWORDS = {
    "all",
    "any",
    "average",
    "count",
    "data",
    "date",
    "each",
    "every",
    "highest",
    "lowest",
    "month",
    "sale",
    "sales",
    "show",
    "sum",
    "total",
    "week",
    "year",
}


SAFE_BUILTINS = {
    "abs": abs,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
}

FORBIDDEN_NAMES = {
    "__builtins__",
    "__import__",
    "compile",
    "eval",
    "exec",
    "exit",
    "getattr",
    "globals",
    "input",
    "locals",
    "open",
    "quit",
    "setattr",
}

FORBIDDEN_METHODS = {
    "chmod",
    "copyfile",
    "dump",
    "dumps",
    "from_csv",
    "from_excel",
    "load",
    "loads",
    "mkdir",
    "popen",
    "read",
    "read_csv",
    "read_excel",
    "read_json",
    "read_parquet",
    "remove",
    "rename",
    "rmdir",
    "save",
    "system",
    "to_clipboard",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_hdf",
    "to_json",
    "to_parquet",
    "to_pickle",
    "unlink",
    "write",
}

FORBIDDEN_NODES = (
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.ClassDef,
    ast.Delete,
    ast.FunctionDef,
    ast.Global,
    ast.Import,
    ast.ImportFrom,
    ast.Lambda,
    ast.Nonlocal,
    ast.Raise,
    ast.Try,
    ast.While,
    ast.With,
)


def init_state():
    defaults = {
        "df": None,
        "working_df": None,
        "chat_history": [],
        "last_chart_spec": None,
        "last_report": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def call_ollama(prompt, model, ollama_url, temperature=0.2, timeout=120, num_predict=500):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    response = requests.post(ollama_url, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json().get("response", "").strip()


def load_dataset(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return load_csv_robust(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    if name.endswith(".json"):
        return pd.read_json(uploaded_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    raise ValueError("Unsupported file type. Upload CSV, Excel, JSON, or Parquet.")


def load_csv_robust(uploaded_file):
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("The uploaded CSV file is empty.")

    attempts = [
        {"encoding": "utf-8-sig", "sep": None, "engine": "python"},
        {"encoding": "utf-8", "sep": None, "engine": "python"},
        {"encoding": "cp1252", "sep": None, "engine": "python"},
        {"encoding": "latin1", "sep": None, "engine": "python"},
        {"encoding": "utf-16", "sep": None, "engine": "python"},
        {"encoding": "utf-8-sig", "sep": ",", "engine": "python"},
        {"encoding": "utf-8-sig", "sep": ";", "engine": "python"},
        {"encoding": "utf-8-sig", "sep": "\t", "engine": "python"},
        {"encoding": "utf-8-sig", "sep": "|", "engine": "python"},
    ]
    errors = []
    for options in attempts:
        try:
            df = pd.read_csv(BytesIO(raw), on_bad_lines="skip", **options)
            if df.shape[1] == 1 and options.get("sep") is None:
                continue
            df.columns = [str(col).strip().replace("\ufeff", "") for col in df.columns]
            unnamed = [col for col in df.columns if str(col).lower().startswith("unnamed")]
            if len(unnamed) == len(df.columns):
                continue
            return df
        except Exception as exc:
            label = f"encoding={options.get('encoding')}, sep={options.get('sep')}"
            errors.append(f"{label}: {exc}")

    try:
        sample = raw[:4096].decode("utf-8-sig", errors="replace")
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        df = pd.read_csv(BytesIO(raw), encoding="utf-8-sig", sep=dialect.delimiter, engine="python", on_bad_lines="skip")
        df.columns = [str(col).strip().replace("\ufeff", "") for col in df.columns]
        return df
    except Exception as exc:
        errors.append(f"sniffer: {exc}")

    raise ValueError(
        "Could not read this CSV. It may have an unusual encoding, delimiter, or broken rows. "
        "Tried UTF-8, UTF-8 BOM, CP1252, Latin-1, UTF-16, comma, semicolon, tab, and pipe delimiters. "
        f"Last errors: {' | '.join(errors[-3:])}"
    )


def coerce_dates(df):
    result = df.copy()
    for col in result.columns:
        if result[col].dtype == "object":
            sample = result[col].dropna().astype(str).head(80)
            if len(sample) == 0:
                continue
            parsed = pd.to_datetime(sample, errors="coerce")
            col_tokens = set(tokenize_text(col))
            month_only = "month" in col_tokens and not col_tokens.intersection({"date", "time", "day", "year", "timestamp"})
            if month_only:
                continue
            date_named = bool(col_tokens.intersection(SEMANTIC_KEYWORDS["date"]))
            if parsed.notna().mean() >= 0.75 or (date_named and parsed.notna().mean() >= 0.5):
                result[col] = pd.to_datetime(result[col], errors="coerce")
    return result


def clean_dataframe(df):
    result = df.copy()
    for col in result.columns:
        if pd.api.types.is_numeric_dtype(result[col]):
            result[col] = result[col].fillna(result[col].median())
        elif pd.api.types.is_datetime64_any_dtype(result[col]):
            result[col] = result[col].fillna(result[col].mode().iloc[0] if not result[col].mode().empty else pd.NaT)
        else:
            result[col] = result[col].fillna("Unknown")
    return result.drop_duplicates()


def get_column_groups(df):
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    categorical = [col for col in df.columns if col not in numeric + datetime_cols]
    return numeric, categorical, datetime_cols


def parse_month_from_text(text):
    lowered = text.lower()
    for name, number in MONTH_LOOKUP.items():
        if re.search(rf"\b{re.escape(name)}\b", lowered):
            return number
    month_number = re.search(r"\bmonth\s*(?:=|is|of)?\s*(1[0-2]|0?[1-9])\b", lowered)
    if month_number:
        return int(month_number.group(1))
    return None


def parse_year_from_text(text):
    match = re.search(r"\b(20\d{2}|19\d{2})\b", text)
    return int(match.group(1)) if match else None


def parse_week_day_range(text):
    lowered = text.lower()
    for word, day_range in ORDINAL_WEEK_LOOKUP.items():
        if re.search(rf"\b{word}\s+week\b|\bweek\s+{word}\b", lowered):
            return day_range
    week_number = re.search(r"\bweek\s*(?:number|no\.?|#)?\s*([1-5])\b", lowered)
    if week_number:
        week = int(week_number.group(1))
        start = ((week - 1) * 7) + 1
        return start, min(start + 6, 31)
    return None


def parse_relative_day_window(text):
    lowered = text.lower()
    match = re.search(r"\blast\s+(\d{1,3})\s+days?\b", lowered)
    if match:
        return int(match.group(1))
    if "last week" in lowered:
        return 7
    if "last month" in lowered:
        return 30
    return None


def parse_quarter_from_text(text):
    lowered = text.lower()
    match = re.search(r"\bq([1-4])\b|\bquarter\s*([1-4])\b", lowered)
    if not match:
        return None
    return int(match.group(1) or match.group(2))


def find_month_column(df):
    candidates = []
    for col in df.columns:
        tokens = set(tokenize_text(col))
        if "month" in tokens or "mon" in tokens:
            candidates.append(col)
    return candidates[0] if candidates else None


def find_week_column(df):
    candidates = []
    for col in df.columns:
        tokens = set(tokenize_text(col))
        if "week" in tokens or "wk" in tokens:
            candidates.append(col)
    return candidates[0] if candidates else None


def month_value_mask(series, month_number):
    month_names = {
        calendar.month_name[month_number].lower(),
        calendar.month_abbr[month_number].lower(),
        str(month_number),
        f"{month_number:02d}",
    }
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce") == month_number
    values = series.astype(str).str.strip().str.lower()
    return values.isin(month_names) | values.str.contains(calendar.month_name[month_number].lower(), na=False)


def week_value_mask(series, day_range):
    start, end = day_range
    week_number = ((start - 1) // 7) + 1
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce") == week_number
    values = series.astype(str).str.strip().str.lower()
    labels = {str(week_number), f"week {week_number}", f"wk {week_number}", f"w{week_number}"}
    return values.isin(labels) | values.str.contains(rf"\b(?:week|wk|w)\s*{week_number}\b", regex=True, na=False)


def parse_time_filter(text):
    return {
        "month": parse_month_from_text(text),
        "year": parse_year_from_text(text),
        "day_range": parse_week_day_range(text),
        "relative_days": parse_relative_day_window(text),
        "quarter": parse_quarter_from_text(text),
    }


def filter_by_time_request(dataframe, request_text):
    filtered = dataframe.copy()
    time_filter = parse_time_filter(request_text)
    if not any(time_filter.values()):
        return filtered

    _, _, datetime_cols = get_column_groups(filtered)
    if datetime_cols:
        date_col = best_column_match(filtered, request_text, role="datetime", min_score=1) or datetime_cols[0]
        dates = pd.to_datetime(filtered[date_col], errors="coerce")
        mask = dates.notna()
        if time_filter["month"]:
            mask &= dates.dt.month == time_filter["month"]
        if time_filter["quarter"]:
            mask &= dates.dt.quarter == time_filter["quarter"]
        if time_filter["year"]:
            mask &= dates.dt.year == time_filter["year"]
        if time_filter["day_range"]:
            start, end = time_filter["day_range"]
            mask &= dates.dt.day.between(start, end)
        if time_filter["relative_days"]:
            max_date = dates.max()
            if pd.notna(max_date):
                start_date = max_date - pd.Timedelta(days=time_filter["relative_days"] - 1)
                mask &= dates.between(start_date, max_date)
        return filtered.loc[mask].copy()

    mask = pd.Series(True, index=filtered.index)
    month_col = find_month_column(filtered)
    week_col = find_week_column(filtered)
    if time_filter["month"] and month_col:
        mask &= month_value_mask(filtered[month_col], time_filter["month"])
    if time_filter["quarter"] and month_col:
        quarter_months = range(((time_filter["quarter"] - 1) * 3) + 1, (time_filter["quarter"] * 3) + 1)
        quarter_mask = pd.Series(False, index=filtered.index)
        for month_number in quarter_months:
            quarter_mask |= month_value_mask(filtered[month_col], month_number)
        mask &= quarter_mask
    if time_filter["day_range"] and week_col:
        mask &= week_value_mask(filtered[week_col], time_filter["day_range"])
    return filtered.loc[mask].copy()


def time_filter_note(request_text):
    time_filter = parse_time_filter(request_text)
    parts = []
    if time_filter["day_range"]:
        start, end = time_filter["day_range"]
        parts.append(f"days {start}-{end}")
    if time_filter["month"]:
        parts.append(calendar.month_name[time_filter["month"]])
    if time_filter["year"]:
        parts.append(str(time_filter["year"]))
    if time_filter["relative_days"]:
        parts.append(f"last {time_filter['relative_days']} days")
    if time_filter["quarter"]:
        parts.append(f"Q{time_filter['quarter']}")
    return ", ".join(parts)


def tokenize_text(text):
    return [part for part in re.split(r"[^a-zA-Z0-9]+", str(text).lower()) if part]


def humanize_column_name(col):
    return " ".join(tokenize_text(col))


def infer_semantic_tags(col, series):
    tokens = set(tokenize_text(col))
    tags = set()
    for tag, keywords in SEMANTIC_KEYWORDS.items():
        if tokens.intersection(keywords):
            tags.add(tag)
    if pd.api.types.is_datetime64_any_dtype(series):
        tags.add("date")
    if pd.api.types.is_numeric_dtype(series):
        tags.add("numeric")
        non_null = series.dropna()
        if not non_null.empty and non_null.nunique() <= max(20, int(len(non_null) * 0.05)):
            tags.add("coded_category")
    else:
        tags.add("category")
    if series.nunique(dropna=True) == len(series.dropna()) and len(series.dropna()) > 0:
        tags.add("unique_identifier")
    return sorted(tags)


def semantic_profile(df):
    numeric, categorical, datetime_cols = get_column_groups(df)
    columns = []
    for col in df.columns:
        series = df[col]
        examples = series.dropna().astype(str).head(6).tolist()
        top_values = series.astype(str).value_counts(dropna=False).head(6).to_dict()
        columns.append(
            {
                "name": col,
                "readable_name": humanize_column_name(col),
                "dtype": str(series.dtype),
                "role": (
                    "datetime"
                    if col in datetime_cols
                    else "measure"
                    if col in numeric
                    else "dimension"
                ),
                "semantic_tags": infer_semantic_tags(col, series),
                "missing": int(series.isna().sum()),
                "unique": int(series.nunique(dropna=True)),
                "examples": examples,
                "top_values": top_values,
            }
        )
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "datetime_columns": datetime_cols,
        "columns": columns,
    }


def semantic_context(df):
    return json.dumps(semantic_profile(df), indent=2, default=str)


def detect_question_terms(question):
    tokens = set(tokenize_text(question))
    expanded = set(tokens)
    for term, synonyms in BUSINESS_TERMS.items():
        if term in tokens or tokens.intersection(synonyms):
            expanded.add(term)
            expanded.update(synonyms)
    return expanded


def score_column_for_question(col, series, question_terms):
    column_tokens = set(tokenize_text(col))
    readable = humanize_column_name(col)
    tags = set(infer_semantic_tags(col, series))
    score = 0
    score += 5 * len(column_tokens.intersection(question_terms))
    score += 2 * len(tags.intersection(question_terms))
    for term in question_terms:
        if term in readable:
            score += 3
    for term in question_terms:
        for token in column_tokens:
            if difflib.SequenceMatcher(None, term, token).ratio() >= 0.82:
                score += 2
    examples = " ".join(series.dropna().astype(str).head(20).tolist()).lower()
    for term in question_terms:
        if term and term in examples:
            score += 1
    return score


def candidate_columns(df, question, role=None, limit=8):
    terms = detect_question_terms(question)
    numeric, categorical, datetime_cols = get_column_groups(df)
    if role == "measure":
        columns = numeric
    elif role == "dimension":
        columns = categorical + datetime_cols
    elif role == "datetime":
        columns = datetime_cols
    else:
        columns = df.columns.tolist()
    scored = []
    for col in columns:
        score = score_column_for_question(col, df[col], terms)
        scored.append({"column": col, "score": score, "dtype": str(df[col].dtype)})
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:limit]


def best_column_match(df, question, role=None, min_score=2):
    candidates = candidate_columns(df, question, role=role, limit=1)
    if candidates and candidates[0]["score"] >= min_score:
        return candidates[0]["column"]
    return None


def normalize_value_text(value):
    return " ".join(tokenize_text(value))


def question_phrases(question, max_words=6):
    tokens = tokenize_text(question)
    phrases = set()
    for width in range(1, min(max_words, len(tokens)) + 1):
        for start in range(len(tokens) - width + 1):
            phrases.add(" ".join(tokens[start : start + width]))
    return phrases


def filterable_value_columns(df):
    numeric, categorical, _ = get_column_groups(df)
    columns = list(categorical)
    for col in numeric:
        if df[col].nunique(dropna=True) <= min(100, max(20, int(len(df) * 0.05))):
            columns.append(col)
    return columns


def match_dataset_values(df, question, limit=20):
    normalized_question = normalize_value_text(question)
    phrases = question_phrases(question)
    matches = []
    for col in filterable_value_columns(df):
        series = df[col].dropna()
        if series.empty:
            continue
        unique_values = series.astype(str).drop_duplicates()
        if len(unique_values) > 50000:
            continue
        for actual_value in unique_values:
            normalized_value = normalize_value_text(actual_value)
            if (
                not normalized_value
                or normalized_value in VALUE_MATCH_STOPWORDS
                or (len(normalized_value) < 3 and not normalized_value.isdigit())
            ):
                continue
            exact = bool(re.search(rf"\b{re.escape(normalized_value)}\b", normalized_question))
            score = 100 + len(normalized_value) if exact else 0
            matched_phrase = normalized_value if exact else None
            if not exact and len(normalized_value) >= 4:
                closest = max(
                    phrases,
                    key=lambda phrase: difflib.SequenceMatcher(None, normalized_value, phrase).ratio(),
                    default="",
                )
                ratio = difflib.SequenceMatcher(None, normalized_value, closest).ratio()
                threshold = 0.9 if len(tokenize_text(normalized_value)) == 1 else 0.84
                if ratio >= threshold:
                    score = int(ratio * 100)
                    matched_phrase = closest
            if score:
                if matched_phrase and re.search(
                    rf"\b(?:by|per|every|each)\s+(?:\w+\s+)?{re.escape(matched_phrase)}\b",
                    normalized_question,
                ):
                    continue
                rows = int(series.astype(str).str.casefold().eq(str(actual_value).casefold()).sum())
                matches.append(
                    {
                        "column": col,
                        "value": actual_value,
                        "matched_phrase": matched_phrase,
                        "match_type": "exact" if exact else "fuzzy",
                        "score": score,
                        "rows": rows,
                    }
                )
    matches.sort(key=lambda match: (match["score"], len(str(match["value"]))), reverse=True)
    selected = []
    seen = set()
    for match in matches:
        key = (match["column"], str(match["value"]).casefold())
        if key not in seen:
            seen.add(key)
            selected.append(match)
        if len(selected) >= limit:
            break
    return selected


def ambiguous_value_match_message(matches):
    by_phrase = {}
    for match in matches:
        by_phrase.setdefault(match["matched_phrase"], []).append(match)
    for phrase, candidates in by_phrase.items():
        high_confidence = [match for match in candidates if match["score"] >= 90]
        columns = {match["column"] for match in high_confidence}
        if phrase and len(columns) > 1:
            options = ", ".join(f"{match['column']} = {match['value']}" for match in high_confidence[:6])
            return f"I found `{phrase}` in multiple columns. Which one should I filter on: {options}?"
    return None


def apply_value_filters(dataframe, matches):
    filtered = dataframe.copy()
    if not matches:
        return filtered
    by_column = {}
    for match in matches:
        by_column.setdefault(match["column"], []).append(str(match["value"]).strip().casefold())
    for col, values in by_column.items():
        if col not in filtered.columns:
            continue
        normalized_series = filtered[col].astype(str).str.strip().str.casefold()
        filtered = filtered.loc[normalized_series.isin(values)].copy()
    return filtered


def value_filter_note(matches):
    if not matches:
        return ""
    labels = [f"{match['column']} = {match['value']}" for match in matches]
    return ", ".join(labels)


def requested_group_columns(df, question, excluded_columns=None):
    excluded = set(excluded_columns or [])
    _, dimensions, datetime_cols = get_column_groups(df)
    normalized_question = normalize_value_text(question)
    grouping_phrases = re.findall(r"\b(?:by|per|across)\s+(.+?)(?=\b(?:in|for|during|where|with)\b|$)", normalized_question)
    grouping_phrases.extend(re.findall(r"\bevery\s+([a-z0-9_ ]+?)(?=\b(?:as|by|per|in|for|during|where|with)\b|$)", normalized_question))
    grouping_text = " ".join(grouping_phrases).strip()
    if not grouping_text:
        return []
    terms = set(tokenize_text(grouping_text))
    terms.discard("every")
    requested = []
    for col in dimensions + datetime_cols:
        if col in excluded:
            continue
        tokens = set(tokenize_text(col))
        explicit = bool(tokens.intersection(terms)) or humanize_column_name(col) in grouping_text
        if explicit:
            score = len(tokens.intersection(terms)) * 10
            requested.append((col, score))
    if requested:
        return [col for col, _ in sorted(requested, key=lambda item: item[1], reverse=True)[:3]]
    alias_candidates = candidate_columns(df, grouping_text, role="dimension", limit=1)
    if alias_candidates and alias_candidates[0]["score"] >= 2:
        return [alias_candidates[0]["column"]]
    return []


def detect_intent(question):
    text = question.lower()
    if any(word in text for word in ["chart", "graph", "plot", "visual", "show me", "visualize"]):
        return "chart"
    if any(word in text for word in ["highest", "maximum", "max", "top", "best", "largest"]):
        return "rank_desc"
    if any(word in text for word in ["lowest", "minimum", "min", "bottom", "worst", "smallest"]):
        return "rank_asc"
    if any(word in text for word in ["average", "mean", "avg"]):
        return "average"
    if any(word in text for word in ["total", "sum", "overall"]):
        return "sum"
    if any(word in text for word in ["count", "how many", "frequency", "distribution"]):
        return "count"
    if any(word in text for word in ["missing", "null", "blank", "empty"]):
        return "missing"
    if "duplicate" in text:
        return "duplicates"
    if "correlation" in text or "relationship" in text:
        return "correlation"
    terms = detect_question_terms(question)
    if any(marker in text for marker in [" by ", " per ", " as per ", " across "]) and terms.intersection(
        {"sale", "sales", "revenue", "profit", "amount", "quantity", "units", "score"}
    ):
        return "sum"
    return "summary"


def ambiguity_message(df, question):
    intent = detect_intent(question)
    requested_time = parse_time_filter(question)
    _, _, datetime_cols_for_time = get_column_groups(df)
    if requested_time["day_range"] and not datetime_cols_for_time and not find_week_column(df):
        return (
            "I can filter by a week, but this dataset does not appear to have a date column or week column. "
            "Upload/include a date column, or ask using the available time column."
        )
    if (requested_time["month"] or requested_time["quarter"]) and not datetime_cols_for_time and not find_month_column(df):
        return (
            "I can filter by month or quarter, but this dataset does not appear to have a date or month column. "
            "Upload/include a date/month column, or ask without that time filter."
        )
    measure_candidates = candidate_columns(df, question, role="measure", limit=3)
    dimension_candidates = candidate_columns(df, question, role="dimension", limit=3)
    needs_measure = intent in {"rank_desc", "rank_asc", "average", "sum", "chart"}
    if intent in {"rank_desc", "rank_asc"} and any(
        word in question.lower() for word in ["best", "worst", "perform", "performance"]
    ):
        strong_measure = measure_candidates[0] if measure_candidates else None
        if not strong_measure or strong_measure["score"] < 3:
            numeric, _, _ = get_column_groups(df)
            if len(numeric) > 1:
                return (
                    "I can answer that, but I need to know how to define performance for this dataset. "
                    f"Choose a metric such as: {', '.join(numeric[:8])}."
                )
    top_measure = measure_candidates[0] if measure_candidates else None
    if needs_measure and (not top_measure or top_measure["score"] < 2):
        numeric, _, _ = get_column_groups(df)
        if len(numeric) > 1:
            return (
                "I need one detail before calculating this: which numeric column should I treat as the main metric? "
                f"Likely options are: {', '.join(numeric[:8])}."
            )
    if intent in {"rank_desc", "rank_asc", "sum", "average", "count", "chart"}:
        top_dimension = dimension_candidates[0] if dimension_candidates else None
        if " by " in question.lower() and (not top_dimension or top_dimension["score"] < 2):
            _, categorical, datetime_cols = get_column_groups(df)
            options = categorical + datetime_cols
            if options:
                return (
                    "I could not confidently identify the grouping column. "
                    f"Possible grouping columns are: {', '.join(options[:8])}."
                )
    return None


def compact_profile(df):
    numeric, categorical, datetime_cols = get_column_groups(df)
    semantics = semantic_profile(df)
    missing = df.isna().sum()
    profile = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": [
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "missing": int(missing[col]),
                "unique": int(df[col].nunique(dropna=True)),
            }
            for col in df.columns
        ],
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "datetime_columns": datetime_cols,
        "semantic_columns": semantics["columns"],
        "duplicates": int(df.duplicated().sum()),
        "sample_rows": df.head(8).astype(str).to_dict(orient="records"),
    }
    if numeric:
        profile["numeric_summary"] = df[numeric].describe().round(3).fillna("").to_dict()
    if categorical:
        profile["top_categories"] = {
            col: df[col].astype(str).value_counts(dropna=False).head(8).to_dict()
            for col in categorical[:10]
        }
    return profile


def dataframe_context(df):
    profile = compact_profile(df)
    return json.dumps(profile, indent=2, default=str)


class SafeAnalysisValidator(ast.NodeVisitor):
    def visit(self, node):
        if isinstance(node, FORBIDDEN_NODES):
            raise ValueError(f"Blocked unsafe Python syntax: {type(node).__name__}")
        return super().visit(node)

    def visit_Name(self, node):
        if node.id in FORBIDDEN_NAMES:
            raise ValueError(f"Blocked unsafe name: {node.id}")

    def visit_Attribute(self, node):
        if node.attr.startswith("__") or node.attr in FORBIDDEN_METHODS:
            raise ValueError(f"Blocked unsafe attribute or method: {node.attr}")
        self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_NAMES:
            raise ValueError(f"Blocked unsafe call: {node.func.id}")
        if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_METHODS:
            raise ValueError(f"Blocked unsafe method call: {node.func.attr}")
        self.generic_visit(node)


def validate_analysis_code(code):
    if not code or not code.strip():
        raise ValueError("The model did not provide analysis code.")
    if len(code) > 5000:
        raise ValueError("Generated analysis code is too long.")
    tree = ast.parse(code, mode="exec")
    SafeAnalysisValidator().visit(tree)
    return tree


def normalize_plan(plan):
    if not isinstance(plan, dict):
        return {}
    code = str(plan.get("code") or "").strip()
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?", "", code).strip()
        code = re.sub(r"```$", "", code).strip()
    return {
        "analysis_type": plan.get("analysis_type") or "analysis",
        "code": code,
        "explanation": plan.get("explanation") or "",
    }


def find_column_in_question(columns, question):
    question_lower = question.lower()
    for col in sorted(columns, key=len, reverse=True):
        if col.lower() in question_lower:
            return col
    return None


def heuristic_analysis_plan(df, question, reason="Using built-in planner.", detected_filters=None):
    numeric, categorical, datetime_cols = get_column_groups(df)
    question_lower = question.lower()
    intent = detect_intent(question)
    metric_col = find_column_in_question(numeric, question) or best_column_match(df, question, role="measure")
    excluded_columns = [match["column"] for match in (detected_filters or [])]
    group_cols = requested_group_columns(df, question, excluded_columns=excluded_columns)
    group_col = group_cols[0] if group_cols else find_column_in_question(categorical + datetime_cols, question) or best_column_match(
        df, question, role="dimension"
    )
    any_col = find_column_in_question(df.columns.tolist(), question) or best_column_match(df, question)
    group_target = group_cols if group_cols else ([group_col] if group_col else [])
    group_expression = repr(group_target[0]) if len(group_target) == 1 else repr(group_target)

    if "missing" in question_lower or "null" in question_lower or "blank" in question_lower:
        code = "result = df.isna().sum().sort_values(ascending=False)"
        explanation = "I calculated missing values for every column."
    elif "duplicate" in question_lower:
        code = "result = {'duplicate_rows': int(df.duplicated().sum()), 'total_rows': int(len(df))}"
        explanation = "I counted duplicate rows in the dataset."
    elif "column" in question_lower and ("list" in question_lower or "name" in question_lower):
        code = "result = list(df.columns)"
        explanation = "I listed the dataset columns."
    elif "row" in question_lower and ("how many" in question_lower or "count" in question_lower):
        code = "result = {'rows': int(len(df)), 'columns': int(len(df.columns))}"
        explanation = "I counted the rows and columns in the dataset."
    elif "correlation" in question_lower or "correlat" in question_lower:
        code = "result = df.select_dtypes(include=np.number).corr(numeric_only=True).round(3)"
        explanation = "I calculated correlations across numeric columns."
    elif any(word in question_lower for word in ["highest", "maximum", "max", "top"]):
        metric_col = metric_col or (numeric[0] if numeric else None)
        if group_target and metric_col:
            code = f"result = df.groupby({group_expression}, dropna=False)[{metric_col!r}].sum().sort_values(ascending=False).head(10)"
            explanation = f"I grouped by {', '.join(group_target)} and ranked total {metric_col} from highest to lowest."
        elif metric_col:
            code = f"result = df.sort_values({metric_col!r}, ascending=False).head(10)"
            explanation = f"I ranked rows by {metric_col} from highest to lowest."
        else:
            code = "result = df.head(10)"
            explanation = "I returned the first matching rows because no numeric ranking column was clear."
    elif any(word in question_lower for word in ["lowest", "minimum", "min", "bottom"]):
        metric_col = metric_col or (numeric[0] if numeric else None)
        if group_target and metric_col:
            code = f"result = df.groupby({group_expression}, dropna=False)[{metric_col!r}].sum().sort_values(ascending=True).head(10)"
            explanation = f"I grouped by {', '.join(group_target)} and ranked total {metric_col} from lowest to highest."
        elif metric_col:
            code = f"result = df.sort_values({metric_col!r}, ascending=True).head(10)"
            explanation = f"I ranked rows by {metric_col} from lowest to highest."
        else:
            code = "result = df.head(10)"
            explanation = "I returned the first matching rows because no numeric ranking column was clear."
    elif intent == "average" or any(word in question_lower for word in ["average", "mean", "avg"]):
        metric_col = metric_col or (numeric[0] if numeric else None)
        if group_target and metric_col:
            code = f"result = df.groupby({group_expression}, dropna=False)[{metric_col!r}].mean().sort_values(ascending=False)"
            explanation = f"I calculated average {metric_col} by {', '.join(group_target)}."
        elif metric_col:
            code = f"result = float(df[{metric_col!r}].mean())"
            explanation = f"I calculated the average of {metric_col}."
        else:
            code = "result = df.describe(include='all').transpose()"
            explanation = "I generated summary statistics because no numeric column was clear."
    elif intent == "sum" or any(word in question_lower for word in ["total", "sum"]):
        metric_col = metric_col or (numeric[0] if numeric else None)
        if group_target and metric_col:
            code = f"result = df.groupby({group_expression}, dropna=False)[{metric_col!r}].sum().sort_values(ascending=False)"
            explanation = f"I calculated total {metric_col} by {', '.join(group_target)}."
        elif metric_col:
            code = f"result = float(df[{metric_col!r}].sum())"
            explanation = f"I calculated the total of {metric_col}."
        else:
            code = "result = df.select_dtypes(include=np.number).sum().sort_values(ascending=False)"
            explanation = "I calculated totals for all numeric columns."
    elif "count" in question_lower or "how many" in question_lower:
        group_target = group_target or ([any_col] if any_col else [])
        if group_target:
            code = f"result = df.groupby({repr(group_target[0]) if len(group_target) == 1 else repr(group_target)}, dropna=False).size().sort_values(ascending=False)"
            explanation = f"I counted records by {', '.join(group_target)}."
        else:
            code = "result = int(len(df))"
            explanation = "I counted rows in the dataset."
    elif any(word in question_lower for word in ["chart", "graph", "plot", "visual", "bar", "line", "scatter"]):
        metric_col = metric_col or (numeric[0] if numeric else None)
        group_col = group_col or (categorical[0] if categorical else datetime_cols[0] if datetime_cols else None)
        color_col = group_target[1] if len(group_target) > 1 else None
        chart_type = "bar"
        if "line" in question_lower and datetime_cols:
            chart_type = "line"
            group_col = group_col or datetime_cols[0]
        elif "scatter" in question_lower and len(numeric) >= 2:
            chart_type = "scatter"
            group_col = numeric[0]
            metric_col = numeric[1]
        code = (
            f"result = df.groupby({group_col!r}, dropna=False)[{metric_col!r}].sum().sort_values(ascending=False) "
            if group_col and metric_col and chart_type != "scatter"
            else "result = df.head(100)"
        )
        code += (
            f"\nchart_spec = {{'chart_type': {chart_type!r}, 'x': {group_col!r}, 'y': {metric_col!r}, "
            f"'color': {color_col!r}, 'aggregation': 'sum', 'filter_request': {question!r}, 'title': 'Generated chart', "
            f"'reason': 'Built from the question.'}}"
        )
        explanation = "I prepared a chart based on the available columns."
    else:
        code = "result = df.describe(include='all').transpose()"
        explanation = "I generated a broad dataset summary because the question did not map to a specific calculation."

    note = time_filter_note(question)
    if note and re.search(r"\bdf\b", code):
        code = "temp = filter_by_time_request(df, " + repr(question) + ")\n" + re.sub(r"\bdf\b", "temp", code)
        explanation = f"{explanation} I filtered the data to {note} before calculating."

    return {
        "analysis_type": "fallback",
        "code": code,
        "explanation": explanation,
        "planner_note": reason,
    }


def plan_analysis(df, question, model, ollama_url, detected_filters=None):
    numeric, categorical, datetime_cols = get_column_groups(df)
    measure_candidates = candidate_columns(df, question, role="measure", limit=8)
    dimension_candidates = candidate_columns(df, question, role="dimension", limit=8)
    all_candidates = candidate_columns(df, question, limit=12)
    intent = detect_intent(question)
    prompt = f"""
You are a careful Python pandas data analyst.
Return only valid JSON. Do not include markdown.

Create Python code that answers the user question by analyzing the dataframe named df.
The code will run in a restricted environment with pd, np, px, and df available.

First understand the dataset schema semantically, not only by exact column names.
Map user words to likely columns using names, examples, tags, and candidate scores.
For example, "sales" may mean revenue, amount, net value, price, gross, total, or similar metric columns.
For example, "customer" may mean client, user, account, buyer, or similar dimension columns.

Rules:
- Do not import anything.
- Do not read files, write files, use network, use input, use eval, or use exec.
- Do not modify df in place. Use temp = df.copy() if needed.
- Always assign the final answer data to a variable named result.
- If the question is ambiguous, assign result to a short clarification string listing the candidate columns.
- For time/date requests such as "May", "first week of May", "last 30 days", or "Q2", use:
  temp = filter_by_time_request(df, "the original user request")
  Then calculate from temp.
- If the user asks for a graph, also assign chart_spec using this schema:
  {{"chart_type": "bar|line|scatter|histogram|box|pie|heatmap", "x": "column or null", "y": "column or null", "color": "column or null", "aggregation": "sum|mean|median|count|none", "filter_request": "original user request or null", "title": "short title", "reason": "short reason"}}
- Use exact column names from the dataset.
- Keep code short and deterministic.
- For text/category filters, use case-insensitive string matching when useful.
- Value filters listed below have already been applied to df. Do not apply those value filters again; calculate from the already-filtered df.
- If the user asks for a breakdown across multiple dimensions, group by all requested dimension columns.

Return JSON schema:
{{
  "analysis_type": "calculation|lookup|comparison|chart|summary",
  "code": "Python code that assigns result and optional chart_spec",
  "explanation": "one sentence describing the calculation"
}}

Dataset profile:
{dataframe_context(df)}

Semantic schema:
{semantic_context(df)}

Detected user intent:
{intent}

Value filters already applied before your code runs:
{json.dumps(detected_filters or [], indent=2, default=str)}

Likely metric columns for this question:
{json.dumps(measure_candidates, indent=2, default=str)}

Likely grouping/filter columns for this question:
{json.dumps(dimension_candidates, indent=2, default=str)}

Likely columns overall:
{json.dumps(all_candidates, indent=2, default=str)}

Numeric columns:
{numeric}

Categorical columns:
{categorical}

Datetime columns:
{datetime_cols}

User question:
{question}
"""
    try:
        raw = call_ollama(prompt, model, ollama_url, temperature=0.0, timeout=45, num_predict=350)
        plan = normalize_plan(extract_json(raw))
        if plan.get("code"):
            return plan
        return heuristic_analysis_plan(df, question, "Ollama did not return executable JSON.", detected_filters)
    except Exception as exc:
        return heuristic_analysis_plan(df, question, f"Ollama planner was unavailable or too slow: {exc}", detected_filters)


def execute_analysis_code(df, code):
    tree = validate_analysis_code(code)
    namespace = {
        "__builtins__": SAFE_BUILTINS,
        "df": df.copy(),
        "np": np,
        "pd": pd,
        "px": px,
        "filter_by_time_request": filter_by_time_request,
        "result": None,
        "chart_spec": None,
        "fig": None,
    }
    exec(compile(tree, filename="<ai_analysis>", mode="exec"), namespace, namespace)
    result = namespace.get("result")
    chart_spec = namespace.get("chart_spec")
    fig = namespace.get("fig")
    return result, chart_spec, fig


def result_for_prompt(result):
    if isinstance(result, pd.DataFrame):
        preview = result.head(80)
        return f"DataFrame shape: {result.shape}\n{preview.to_string(index=False)}"
    if isinstance(result, pd.Series):
        preview = result.head(80)
        return f"Series length: {len(result)}\n{preview.to_string()}"
    if isinstance(result, np.generic):
        return str(result.item())
    if isinstance(result, (list, tuple, set)):
        return json.dumps(list(result)[:80], indent=2, default=str)
    if isinstance(result, dict):
        return json.dumps(result, indent=2, default=str)
    return str(result)


def summarize_executed_result(df, question, plan, result, model, ollama_url):
    prompt = f"""
You are an expert data analyst.

The user's question was answered by running pandas code on the full dataset.
Summarize the actual result clearly and directly. Do not invent values.
If the result is empty, explain what that means and suggest a likely follow-up.

User question:
{question}

Analysis performed:
{plan.get("explanation", "")}

Executed code:
{plan.get("code", "")}

Actual result:
{result_for_prompt(result)}

Dataset shape:
{df.shape}

Answer:
"""
    return call_ollama(prompt, model, ollama_url, temperature=0.2)


def format_executed_answer(question, plan, result):
    explanation = plan.get("explanation") or "I ran a pandas calculation on the uploaded dataset."
    if plan.get("applied_value_filters"):
        explanation += f" Filter applied: {value_filter_note(plan['applied_value_filters'])}."
    if isinstance(result, pd.DataFrame):
        if result.empty:
            return f"{explanation}\n\nThe calculation returned no matching rows."
        return f"{explanation}\n\nI found {len(result):,} row(s). The result table is shown below."
    if isinstance(result, pd.Series):
        if result.empty:
            return f"{explanation}\n\nThe calculation returned an empty result."
        if len(result) <= 12:
            values = "\n".join(f"- {idx}: {val}" for idx, val in result.items())
            return f"{explanation}\n\n{values}"
        return f"{explanation}\n\nI found {len(result):,} result values. The result table is shown below."
    if isinstance(result, np.generic):
        result = result.item()
    if isinstance(result, dict):
        values = "\n".join(f"- {key}: {value}" for key, value in list(result.items())[:20])
        return f"{explanation}\n\n{values}"
    if isinstance(result, (list, tuple, set)):
        values = "\n".join(f"- {value}" for value in list(result)[:20])
        return f"{explanation}\n\n{values}"
    if isinstance(result, str):
        return result if result.strip().endswith("?") else f"{explanation}\n\n{result}"
    return f"{explanation}\n\nAnswer: {result}"


def auto_insights(df):
    insights = []
    numeric, categorical, datetime_cols = get_column_groups(df)
    insights.append(f"Dataset has {df.shape[0]:,} rows and {df.shape[1]:,} columns.")

    duplicate_count = int(df.duplicated().sum())
    if duplicate_count:
        insights.append(f"{duplicate_count:,} duplicate rows were detected.")

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        top_missing = ", ".join(f"{idx} ({val:,})" for idx, val in missing.head(5).items())
        insights.append(f"Missing values appear most in: {top_missing}.")
    else:
        insights.append("No missing values were detected.")

    for col in numeric[:8]:
        series = df[col].dropna()
        if series.empty:
            continue
        skew = stats.skew(series) if len(series) > 2 else 0
        insights.append(
            f"{col}: average {series.mean():,.2f}, median {series.median():,.2f}, range {series.min():,.2f} to {series.max():,.2f}, skew {skew:,.2f}."
        )

    if len(numeric) >= 2:
        corr = df[numeric].corr(numeric_only=True).abs()
        pairs = []
        for i, left in enumerate(corr.columns):
            for right in corr.columns[i + 1 :]:
                value = corr.loc[left, right]
                if pd.notna(value):
                    pairs.append((left, right, value))
        for left, right, value in sorted(pairs, key=lambda item: item[2], reverse=True)[:3]:
            if value >= 0.5:
                insights.append(f"{left} and {right} show a notable correlation of {value:.2f}.")

    if categorical:
        for col in categorical[:5]:
            top = df[col].astype(str).value_counts(dropna=False).head(1)
            if not top.empty:
                insights.append(f"The most common {col} is {top.index[0]} with {int(top.iloc[0]):,} records.")

    if datetime_cols:
        for col in datetime_cols[:2]:
            insights.append(f"{col} spans from {df[col].min()} to {df[col].max()}.")

    return insights


def detect_outliers(df):
    numeric, _, _ = get_column_groups(df)
    if len(numeric) < 1 or len(df) < 10:
        return pd.DataFrame()
    clean_numeric = df[numeric].replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean_numeric) < 10:
        return pd.DataFrame()
    model = IsolationForest(contamination="auto", random_state=42)
    predictions = model.fit_predict(clean_numeric)
    scores = model.decision_function(clean_numeric)
    result = df.loc[clean_numeric.index].copy()
    result["outlier_score"] = scores
    result["is_outlier"] = predictions == -1
    return result[result["is_outlier"]].sort_values("outlier_score").head(50)


def extract_json(text):
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def fallback_chart_spec(df, request_text, reason="Built-in chart planner was used."):
    numeric, categorical, datetime_cols = get_column_groups(df)
    metric_col = best_column_match(df, request_text, role="measure") or (numeric[0] if numeric else None)
    group_cols = requested_group_columns(df, request_text)
    x_col = group_cols[0] if group_cols else (datetime_cols[0] if datetime_cols else categorical[0] if categorical else None)
    color_col = group_cols[1] if len(group_cols) > 1 else None
    lowered = request_text.lower()
    chart_type = "bar"
    if any(word in lowered for word in ["trend", "over time", "line"]) and (datetime_cols or x_col):
        chart_type = "line"
    elif "scatter" in lowered and len(numeric) >= 2:
        chart_type = "scatter"
        x_col = numeric[0]
        metric_col = numeric[1]
    elif "distribution" in lowered or "histogram" in lowered:
        chart_type = "histogram"
        x_col = metric_col
        metric_col = None
    return {
        "chart_type": chart_type,
        "x": x_col,
        "y": metric_col,
        "color": color_col,
        "aggregation": "sum" if metric_col and chart_type in {"bar", "line"} else "none",
        "filter_request": request_text if time_filter_note(request_text) else None,
        "title": request_text[:80] or "Generated chart",
        "reason": reason,
    }


def recommend_chart_spec(df, request_text, model, ollama_url, detected_filters=None):
    numeric, categorical, datetime_cols = get_column_groups(df)
    prompt = f"""
You are a data visualization planner. Return only valid JSON.

Choose a chart for the user request using the available dataset columns.

Allowed chart_type values: bar, line, scatter, histogram, box, pie, heatmap.
Use null when a field is not needed.

JSON schema:
{{
  "chart_type": "bar",
  "x": "column name or null",
  "y": "column name or null",
  "color": "column name or null",
  "aggregation": "sum, mean, count, median, or none",
  "filter_request": "original user request if it contains a time/date filter, otherwise null",
  "title": "short title",
  "reason": "short reason"
}}

Columns:
{df.columns.tolist()}

Numeric columns:
{numeric}

Categorical columns:
{categorical}

Date/time columns:
{datetime_cols}

Semantic schema:
{semantic_context(df)}

Value filters already applied before rendering:
{json.dumps(detected_filters or [], indent=2, default=str)}

User request:
{request_text}
"""
    try:
        raw = call_ollama(prompt, model, ollama_url, temperature=0.1, timeout=45, num_predict=250)
        spec = extract_json(raw)
    except Exception as exc:
        spec = fallback_chart_spec(df, request_text, f"AI chart planning was unavailable, so a data-driven fallback was used: {exc}")
    if not spec:
        spec = fallback_chart_spec(df, request_text, "AI did not return a valid chart specification.")
    if time_filter_note(request_text) and not spec.get("filter_request"):
        spec["filter_request"] = request_text
    return spec


def build_chart(df, spec):
    if spec.get("filter_request"):
        df = filter_by_time_request(df, spec["filter_request"])
    chart_type = spec.get("chart_type")
    x = spec.get("x")
    y = spec.get("y")
    color = spec.get("color")
    aggregation = spec.get("aggregation", "none")
    title = spec.get("title") or CHART_TYPES.get(chart_type, "Chart")

    valid_columns = set(df.columns)
    x = x if x in valid_columns else None
    y = y if y in valid_columns else None
    color = color if color in valid_columns else None

    if chart_type == "heatmap":
        numeric = df.select_dtypes(include=np.number)
        if numeric.empty:
            raise ValueError("A correlation heatmap needs numeric columns.")
        fig = px.imshow(numeric.corr(), text_auto=True, aspect="auto", title=title)
        return fig

    if chart_type == "histogram":
        if not x:
            raise ValueError("A histogram needs an x column.")
        return px.histogram(df, x=x, color=color, title=title)

    if chart_type == "scatter":
        if not x or not y:
            raise ValueError("A scatter plot needs x and y columns.")
        return px.scatter(df, x=x, y=y, color=color, title=title)

    if chart_type == "box":
        if not y:
            raise ValueError("A box plot needs a numeric y column.")
        return px.box(df, x=x, y=y, color=color, title=title)

    if chart_type == "line":
        if not x or not y:
            raise ValueError("A line chart needs x and y columns.")
        plot_df = df.sort_values(x)
        if aggregation in {"sum", "mean", "median", "count"}:
            group_cols = [x] + ([color] if color else [])
            if aggregation == "count":
                plot_df = df.groupby(group_cols, dropna=False).size().reset_index(name="count")
                y = "count"
            else:
                plot_df = df.groupby(group_cols, dropna=False)[y].agg(aggregation).reset_index()
        return px.line(plot_df, x=x, y=y, color=color, markers=True, title=title)

    if chart_type == "pie":
        if not x:
            raise ValueError("A pie chart needs a category column.")
        if y:
            plot_df = df.groupby(x, dropna=False)[y].sum().reset_index()
            return px.pie(plot_df, names=x, values=y, title=title)
        plot_df = df[x].astype(str).value_counts().reset_index()
        plot_df.columns = [x, "count"]
        return px.pie(plot_df, names=x, values="count", title=title)

    if not x:
        raise ValueError("A bar chart needs an x column.")
    if y and aggregation in {"sum", "mean", "median"}:
        group_cols = [x] + ([color] if color else [])
        plot_df = df.groupby(group_cols, dropna=False)[y].agg(aggregation).reset_index()
        return px.bar(plot_df, x=x, y=y, color=color, title=title)
    plot_df = df[x].astype(str).value_counts().reset_index()
    plot_df.columns = [x, "count"]
    return px.bar(plot_df, x=x, y="count", title=title)


def answer_question(df, question, model, ollama_url):
    detected_filters = match_dataset_values(df, question)
    value_ambiguity = ambiguous_value_match_message(detected_filters)
    if value_ambiguity:
        return {
            "answer": value_ambiguity,
            "plan": {
                "analysis_type": "clarification",
                "code": "",
                "explanation": "A requested value exists in more than one column.",
            },
            "result": value_ambiguity,
            "chart_spec": None,
            "fig": None,
        }
    clarification = ambiguity_message(df, question)
    if clarification:
        return {
            "answer": clarification,
            "plan": {
                "analysis_type": "clarification",
                "code": "",
                "explanation": "The question was ambiguous for this dataset.",
            },
            "result": clarification,
            "chart_spec": None,
            "fig": None,
        }
    analysis_df = apply_value_filters(df, detected_filters)
    plan = plan_analysis(analysis_df, question, model, ollama_url, detected_filters)
    plan["applied_value_filters"] = detected_filters
    result, chart_spec, fig = execute_analysis_code(analysis_df, plan.get("code", ""))
    answer = format_executed_answer(question, plan, result)
    if fig is None and chart_spec:
        try:
            fig = build_chart(analysis_df, chart_spec)
        except Exception as exc:
            chart_spec["render_error"] = str(exc)
    return {
        "answer": answer,
        "plan": plan,
        "result": result,
        "chart_spec": chart_spec,
        "fig": fig,
    }


def fallback_profile_answer(df, question, model, ollama_url, error):
    prompt = f"""
You are an expert data analyst AI agent.

The pandas execution tool failed, so answer from the dataset profile only.
Be honest about uncertainty and mention that the exact calculation could not run.

Tool error:
{error}

Dataset profile:
{dataframe_context(df)}

User question:
{question}

Answer:
"""
    return call_ollama(prompt, model, ollama_url)


def render_analysis_result(result):
    if isinstance(result, pd.DataFrame):
        st.dataframe(result.head(200), use_container_width=True)
    elif isinstance(result, pd.Series):
        st.dataframe(result.head(200).reset_index(), use_container_width=True)
    elif isinstance(result, (dict, list, tuple, set)):
        st.json(json.loads(json.dumps(result, default=str)))
    elif result is not None:
        st.write(result)


def render_metric_row(df):
    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    numeric, categorical, datetime_cols = get_column_groups(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing cells", f"{missing_values:,}")
    c4.metric("Duplicates", f"{duplicate_rows:,}")
    c5.metric("Numeric cols", f"{len(numeric):,}")


def main():
    init_state()

    with st.sidebar:
        st.header("Agent Settings")
        model = st.text_input("Ollama model", value=DEFAULT_MODEL)
        ollama_url = st.text_input("Ollama generate endpoint", value=DEFAULT_OLLAMA_URL)

        uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls", "json", "parquet"])
        if uploaded_file:
            try:
                df = coerce_dates(load_dataset(uploaded_file))
                st.session_state.df = df
                st.session_state.working_df = df.copy()
                st.session_state.chat_history = []
                st.success("Dataset loaded.")
            except Exception as exc:
                st.error(f"Could not load dataset: {exc}")

        st.divider()
        if st.session_state.working_df is not None:
            if st.button("Clean current dataset", use_container_width=True):
                st.session_state.working_df = clean_dataframe(st.session_state.working_df)
                st.success("Cleaned missing values and duplicates.")
            if st.button("Reset to original", use_container_width=True):
                st.session_state.working_df = st.session_state.df.copy()
                st.success("Dataset reset.")

    st.title("AI Data Analyst Agent")
    st.caption("Local, private data analysis powered by Streamlit and Ollama.")

    if st.session_state.working_df is None:
        st.info("Upload a dataset in the sidebar, or use the included sample_sales.csv file.")
        st.stop()

    df = st.session_state.working_df
    render_metric_row(df)

    tabs = st.tabs(["Overview", "Ask AI", "Charts", "Insights", "Outliers", "Report & Export"])

    with tabs[0]:
        st.subheader("Dataset Preview")
        st.dataframe(df.head(200), use_container_width=True)

        st.subheader("Schema")
        schema = pd.DataFrame(
            {
                "column": df.columns,
                "dtype": [str(df[col].dtype) for col in df.columns],
                "missing": [int(df[col].isna().sum()) for col in df.columns],
                "unique": [int(df[col].nunique(dropna=True)) for col in df.columns],
            }
        )
        st.dataframe(schema, use_container_width=True)

        st.subheader("Summary Statistics")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    with tabs[1]:
        st.subheader("Ask Questions")
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask anything about the dataset")
        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking through the data..."):
                    try:
                        analysis = answer_question(df, question, model, ollama_url)
                        answer = analysis["answer"]
                    except Exception as exc:
                        try:
                            answer = fallback_profile_answer(df, question, model, ollama_url, exc)
                            analysis = None
                        except Exception:
                            answer = f"I could not complete the analysis. Check that Ollama is running and the selected model is available. Error: {exc}"
                            analysis = None
                    st.markdown(answer)
                    if analysis and analysis.get("fig") is not None:
                        st.plotly_chart(analysis["fig"], use_container_width=True)
                    if analysis:
                        with st.expander("Executed analysis"):
                            if analysis["plan"].get("planner_note"):
                                st.caption(analysis["plan"]["planner_note"])
                            st.code(analysis["plan"].get("code", ""), language="python")
                            render_analysis_result(analysis.get("result"))
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    with tabs[2]:
        st.subheader("Natural Language Chart Builder")
        chart_request = st.text_input("Describe the graph you want", placeholder="Example: show monthly sales by region")
        if st.button("Generate chart from request", use_container_width=True):
            if not chart_request.strip():
                st.warning("Describe the chart you want first.")
            else:
                with st.spinner("Planning and rendering chart..."):
                    try:
                        detected_filters = match_dataset_values(df, chart_request)
                        value_ambiguity = ambiguous_value_match_message(detected_filters)
                        if value_ambiguity:
                            st.warning(value_ambiguity)
                            st.stop()
                        chart_df = apply_value_filters(df, detected_filters)
                        spec = recommend_chart_spec(chart_df, chart_request, model, ollama_url, detected_filters)
                        st.session_state.last_chart_spec = spec
                        fig = build_chart(chart_df, spec)
                        st.plotly_chart(fig, use_container_width=True)
                        if detected_filters:
                            st.caption(f"Filter applied: {value_filter_note(detected_filters)}")
                        st.caption(spec.get("reason", ""))
                    except Exception as exc:
                        st.error(f"Could not generate chart: {exc}")

        if st.session_state.last_chart_spec:
            with st.expander("Last chart specification"):
                st.json(st.session_state.last_chart_spec)

        st.divider()
        st.subheader("Manual Chart Builder")
        numeric, categorical, datetime_cols = get_column_groups(df)
        chart_type = st.selectbox("Chart type", list(CHART_TYPES.keys()), format_func=lambda x: CHART_TYPES[x])
        x_col = st.selectbox("X column", ["None"] + df.columns.tolist())
        y_col = st.selectbox("Y column", ["None"] + df.columns.tolist())
        color_col = st.selectbox("Color/group column", ["None"] + df.columns.tolist())
        aggregation = st.selectbox("Aggregation", ["none", "sum", "mean", "median", "count"])
        if st.button("Render manual chart", use_container_width=True):
            spec = {
                "chart_type": chart_type,
                "x": None if x_col == "None" else x_col,
                "y": None if y_col == "None" else y_col,
                "color": None if color_col == "None" else color_col,
                "aggregation": aggregation,
                "title": CHART_TYPES[chart_type],
            }
            try:
                st.plotly_chart(build_chart(df, spec), use_container_width=True)
            except Exception as exc:
                st.error(str(exc))

    with tabs[3]:
        st.subheader("Automatic Insights")
        for insight in auto_insights(df):
            st.write(f"- {insight}")

        if st.button("Generate AI executive summary", use_container_width=True):
            prompt = f"""
You are a senior data analyst. Create an executive summary for this dataset.
Include data quality, key patterns, possible business implications, and recommended next actions.

Dataset profile:
{dataframe_context(df)}
"""
            with st.spinner("Writing summary..."):
                try:
                    st.markdown(call_ollama(prompt, model, ollama_url))
                except Exception as exc:
                    st.error(f"Ollama error: {exc}")

    with tabs[4]:
        st.subheader("Outlier Detection")
        outliers = detect_outliers(df)
        if outliers.empty:
            st.info("Not enough clean numeric data to run outlier detection.")
        else:
            st.write(f"Showing up to {len(outliers)} likely outlier rows.")
            st.dataframe(outliers, use_container_width=True)

    with tabs[5]:
        st.subheader("Report")
        if st.button("Create final analyst report", use_container_width=True):
            prompt = f"""
You are an expert business data analyst. Write a polished report from this dataset.

Use these sections:
1. Dataset overview
2. Data quality
3. Key metrics and patterns
4. Risks or anomalies
5. Recommended actions
6. Follow-up analysis ideas

Dataset profile:
{dataframe_context(df)}
"""
            with st.spinner("Creating report..."):
                try:
                    st.session_state.last_report = call_ollama(prompt, model, ollama_url)
                except Exception as exc:
                    st.session_state.last_report = f"Ollama error: {exc}"

        if st.session_state.last_report:
            st.markdown(st.session_state.last_report)

        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download current dataset as CSV",
            data=csv_data,
            file_name="analyzed_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
