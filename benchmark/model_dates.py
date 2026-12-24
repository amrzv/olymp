"""Look up a model date only during an active evaluation."""

import logging
from datetime import datetime, timezone
from urllib.request import urlopen

from bs4 import BeautifulSoup

log = logging.getLogger(__name__)
GEMINI_MODEL_VERSIONS = "https://docs.cloud.google.com/gemini/platform/models/model-versions"
HF_REPOS = {
    "google/gemma-4-12b-qat": "google/gemma-4-12B-it-qat-q4_0-gguf",
    "mathstral-7b-v0.1": "mistralai/mathstral-7B-v0.1",
    "phi-3.1-mini-128k-instruct": "lmstudio-community/Phi-3.1-mini-128k-instruct-GGUF",
    "phi-4-mini-reasoning": "microsoft/Phi-4-mini-reasoning",
    "utter-project_eurollm-22b-instruct-2512": "utter-project/EuroLLM-22B-Instruct-2512",
    "qwen/qwen3.8-27b": "Qwen/Qwen3.8-27B",
    "meta/muse-glimmer": "meta-models/Muse-Glimmer-30B",
    "deepseek-r1-distill-qwen-32b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
}


def _gemini_release_date(model):
    # The Gemini Developer API's Model resource has no creation or release timestamp.
    model_id = model.removeprefix("models/")
    with urlopen(GEMINI_MODEL_VERSIONS, timeout=60) as response:
        page = BeautifulSoup(response.read(), "html.parser")
    for table in page.find_all("table"):
        rows = table.find_all("tr")
        if not rows:
            continue
        columns = [cell.get_text(strip=True).lower() for cell in rows[0].find_all(["th", "td"])]
        if "model id" not in columns or "release date" not in columns:
            continue
        model_col, date_col = columns.index("model id"), columns.index("release date")
        for row in rows[1:]:
            cells = row.find_all(["th", "td"], recursive=False)
            if len(cells) > max(model_col, date_col) and cells[model_col].get_text(strip=True) == model_id:
                date = " ".join(cells[date_col].stripped_strings)
                return datetime.strptime(date, "%B %d, %Y").date().isoformat()
    raise ValueError(f"No published release date for {model_id}")


def fetch_date(agent):
    model = agent.model
    if agent.name in ("openai", "grok"):
        stamp = datetime.fromtimestamp(agent.client().models.retrieve(model, timeout=60).created, timezone.utc)
    elif agent.name == "anthropic":
        stamp = agent.client().models.retrieve(model, timeout=60).created_at
    elif agent.name == "gemini":
        return _gemini_release_date(model)
    elif agent.name == "local":
        from huggingface_hub import model_info

        repo = HF_REPOS.get(model, model)
        info = model_info(repo, timeout=60)
        stamp = info.created_at or info.last_modified
    else:
        return None
    if stamp is None or stamp.timestamp() <= 0:
        raise ValueError("Unknown timestamp")
    return stamp.astimezone(timezone.utc).date().isoformat()


def refresh_model_date(agent):
    try:
        return fetch_date(agent)
    except Exception as exc:
        log.warning("%s: date refresh failed (%s); leaving cached metadata unchanged.", agent.model, type(exc).__name__)
