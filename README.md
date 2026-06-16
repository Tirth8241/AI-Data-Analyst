# AI Data Analyst Agent

A local Streamlit + Ollama data analysis agent. Upload a dataset, ask natural-language questions, generate charts, clean data, and create analyst-style reports.

## Features

- Load CSV, Excel, JSON, and Parquet files
- Robust CSV loading across common encodings and delimiters
- Preview schema, missing values, duplicates, and summary statistics
- Ask questions about the uploaded dataset
- Answer questions by generating and executing safe pandas analysis code
- Generate charts from plain English requests
- Apply time filters in analysis and charts, such as May, Q2, first week of May, or last 30 days
- Resolve mentioned values inside dataset columns and filter before calculating results
- Create manual charts with UI controls
- Clean missing values and duplicates
- Generate executive summaries and final reports
- Export cleaned CSV files

## How The Agent Answers Questions

The Ask AI tab uses a tool-style workflow:

1. Ollama creates a short pandas analysis plan for the uploaded dataframe.
2. The app validates the generated code and blocks imports, file operations, network-style calls, eval, exec, and similar unsafe actions.
3. The app executes the code against a copy of the dataframe.
4. The app displays the actual computed result and renders a chart when the question asks for one.

This is more accurate than asking the model to answer from a dataset summary alone.

The app also includes a deterministic time-filter helper for questions like:

- `total sales in first week of May`
- `show revenue for Q2 2025`
- `plot orders for last 30 days`
- `average amount in May by region`
- `revenue for a named category by territory`
- `value for each representative per city`

Value-based questions do not require the user to name the filter column. The app searches dimension values, applies matched filters, then calculates the requested metric and breakdown. If the same value appears in multiple columns, it asks which column to use.

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Install and start Ollama:

```bash
ollama pull qwen2.5:3b
ollama serve
```

Run the app:

```bash
streamlit run app.py
```

The default Ollama API endpoint is:

```text
http://localhost:11434
```

You can change the model name in the app sidebar.

## Good Local Models

- `qwen2.5:3b`
- `qwen2.5:7b`
- `qwen2.5:14b`
- `mistral`
- `deepseek-r1`

For lighter local usage, start with `qwen2.5:3b`. Move to `qwen2.5:7b` when the machine has enough available memory and CPU/GPU headroom.
