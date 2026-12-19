"""List accessible EPFL AIaaS model IDs. Run only through annot's shared lock."""
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from openai import OpenAI
import os


def main():
    spec = importlib.util.spec_from_file_location('annotation', Path(__file__).with_name('annotate.py'))
    annotation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(annotation)
    annotation.load_key()
    client = OpenAI(base_url=annotation.ENDPOINT,
                    api_key=os.environ['EPFL_AIAAS_API_KEY'], max_retries=0, timeout=60)
    models = sorted([dict(id=model.id, owned_by=getattr(model, 'owned_by', None))
                     for model in client.models.list()], key=lambda row: row['id'])
    out = Path('runs/aiaas-deepseek/model-catalog/models.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(endpoint=annotation.ENDPOINT,
                                  fetched_at=datetime.now(timezone.utc).isoformat(),
                                  models=models), indent=2) + '\n')
    for row in models:
        print(row['id'], flush=True)
    print(f'DONE models={len(models)} generation_requests=0', flush=True)


if __name__ == '__main__':
    main()
